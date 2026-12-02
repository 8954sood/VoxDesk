//! A slow GUI may retain one snapshot of each kind. Producers never wait on stdout.
use crossbeam_queue::ArrayQueue;

pub struct Latest<T>(ArrayQueue<T>);
impl<T> Default for Latest<T> {
    fn default() -> Self {
        Self(ArrayQueue::new(1))
    }
}
impl<T> Latest<T> {
    pub fn publish(&self, value: T) -> bool {
        self.0.force_push(value).is_some()
    }
    pub fn take(&self) -> Option<T> {
        self.0.pop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    #[test]
    fn blocked_writer_cannot_hold_the_publisher_or_build_a_backlog() {
        let mailbox = Arc::new(Latest::default());
        mailbox.publish(0);
        let (blocked, started) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        std::thread::scope(|s| {
            let writer = mailbox.clone();
            s.spawn(move || {
                assert_eq!(writer.take(), Some(0));
                blocked.send(()).unwrap();
                resume.recv().unwrap();
                assert_eq!(writer.take(), Some(100000));
                assert_eq!(writer.take(), None);
            });
            started.recv().unwrap();
            for i in 1..=100000 {
                mailbox.publish(i);
            }
            release.send(()).unwrap();
        });
    }
}
