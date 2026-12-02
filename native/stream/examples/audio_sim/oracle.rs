//! Independent, bounded FIFO of submitted PCM. Check both VAC samples and renderer accounting.
use anyhow::{Result, ensure};
use std::collections::VecDeque;
use voxdesk_stream::audio::Output;

struct Submission {
    start: usize,
    block: Output,
    source: usize,
    source_frames: usize,
}
#[derive(Default)]
pub struct Oracle {
    queued: VecDeque<Submission>,
    pub submitted: usize,
    last_end: usize,
    pub max_age_ms: f64,
    pub window_age_ms: f64,
    pub checked: usize,
}
impl Oracle {
    pub fn submit(&mut self, block: &Output, source: usize, source_frames: usize) {
        self.queued.push_back(Submission {
            start: self.submitted,
            source,
            source_frames,
            block: Output {
                first: block.first,
                len: block.len,
                pcm: block.pcm,
            },
        });
        self.submitted += block.len;
    }
    pub fn verify(
        &mut self,
        dst: &[f32],
        start: usize,
        spans: &[(usize, usize, usize)],
        now: f64,
        mut observed: impl FnMut(usize),
    ) -> Result<()> {
        let mut out = 0;
        for &(at, id, len) in spans {
            ensure!(
                at >= start + out && at + len <= start + dst.len(),
                "overlapping VAC writes"
            );
            ensure!(
                dst[out..at - start].iter().all(|x| *x == 0.),
                "nonzero gap in VAC output"
            );
            ensure!(
                id >= self.last_end,
                "duplicate or reordered wire samples at {id}"
            );
            while self
                .queued
                .front()
                .is_some_and(|b| b.start + b.block.len <= id)
            {
                self.queued.pop_front();
            }
            let b = self
                .queued
                .front()
                .ok_or_else(|| anyhow::anyhow!("played unpublished audio"))?;
            ensure!(
                id >= b.start && id + len <= b.start + b.block.len,
                "invalid publication span"
            );
            let pos = id - b.start;
            ensure!(
                dst[at - start..at - start + len] == b.block.pcm[pos..pos + len],
                "PCM mismatch at {id}"
            );
            let age_ms = (now - b.block.first - pos as f64 / 48000.) * 1000.;
            self.max_age_ms = self.max_age_ms.max(age_ms);
            self.window_age_ms = self.window_age_ms.max(age_ms);
            observed(b.source + (pos + len - 1) * b.source_frames / b.block.len);
            self.last_end = id + len;
            self.checked += len;
            out = at - start + len;
        }
        ensure!(
            dst[out..].iter().all(|x| *x == 0.),
            "unreported VAC samples"
        );
        Ok(())
    }
    pub fn retire(&mut self, consumed: usize) {
        while self
            .queued
            .front()
            .is_some_and(|b| b.start + b.block.len <= consumed)
        {
            self.queued.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxdesk_stream::audio::MAX_OUTPUT;

    #[test]
    fn rejects_corrupt_pcm_duplicate_reads_and_nonzero_padding() {
        let mut oracle = Oracle::default();
        let mut pcm = [0.; MAX_OUTPUT + 1];
        pcm[..2].copy_from_slice(&[0.25, 0.5]);
        oracle.submit(
            &Output {
                first: 0.,
                len: 2,
                pcm,
            },
            0,
            2,
        );
        assert!(oracle.verify(&[0.7], 0, &[(0, 0, 1)], 0., |_| {}).is_err());
        oracle.verify(&[0.25], 0, &[(0, 0, 1)], 0., |_| {}).unwrap();
        assert!(oracle.verify(&[0.25], 1, &[(1, 0, 1)], 0., |_| {}).is_err());
        assert!(oracle.verify(&[0.5], 1, &[], 0., |_| {}).is_err());
    }
}
