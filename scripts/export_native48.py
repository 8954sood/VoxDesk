"""Export the local RefSeparate48 checkpoint. Only required on the model build machine."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAIN = Path(os.environ.get("VOXDESK_TRAINING", r"E:\VoxDesk\training\voxlock48"))
sys.path.insert(0, str(TRAIN))
from refseparate48_infer import load_model, OUT, sha
from fullref48_model import features, timbre
from refmatch48_model import contextual
from joint_model import similarity

PROFILE = ["mag", "k", "v", "rel", "shape", "energy"]
STATES = ["h", "c", "g"]
OUTPUT = ["frames", "h_out", "c_out", "g_out"]
GROUPS = [(0,15,3),(15,25,6),(25,30,16),(30,31,64),(31,32,8)]
N=1536
HOP=384

class Spectra(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n=n
        eye=torch.eye(N,dtype=torch.double)
        m=torch.fft.rfft(eye)
        self.register_buffer('dft',torch.cat([m.real,m.imag],-1).float())

    def spectra(self,fr):
        re,im=fr.split(769,-1)
        # Apply the native analysis taper before the periodic Hann window.
        def window(x,sign,edge):
            left=x[...,1:2]*sign
            right=x[...,-2:-1]*sign if edge else x[...,:1]*0
            a=torch.cat([left,x,right],-1)
            return (.5*x-.25*(a[...,:-2]+a[...,2:])).transpose(1,2)
        vals=[]
        for x,sign in [(re,1),(im,-1)]:
            low=x[...,:257]*(self.n.response.reshape(1,1,257)/3)
            vals.extend([window(x,sign,True),window(low,sign,False)])
        return vals
    @staticmethod
    def mag(r,i):
        return (r*r+i*i).sqrt()

class Enroll(Spectra):
    def __init__(self,n):
        super().__init__(n)
        self.register_buffer('frames',torch.arange(376)[:,None]*384+torch.arange(1536))
        self.register_buffer('short',torch.arange(298)[:,None]*480+torch.arange(1200))
        grid=torch.arange(-19,20)*.33
        taps=.33*torch.sinc(grid)*torch.cos(grid.clamp(-6,6)*(torch.pi/12)).square()
        self.register_buffer('taps',taps[None,None])
    def forward(self,e):
        def windows(x):
            return F.pad(x,(768,768),mode='reflect')[:,self.frames]
        sr,lr,si,li=self.spectra(windows(e)@self.dft)
        lo=F.conv1d(e[:,None],self.taps,padding=19)[:,0]
        zz=(windows(lo)*torch.hann_window(N))@self.dft
        z=self.mag(zz[...,:257],zz[...,769:1026]).transpose(1,2)/3
        mag=self.mag(lr,li)*.56+z*.44
        a=(e*32768)[:,self.short]
        a=a-a.mean(-1,keepdim=True)
        def fb(lag,bank):
            q=a-.97*torch.cat([a[:,:,:lag],a[:,:,:-lag]],-1)
            fft=(q*torch.hamming_window(1200))@self.dft[:1200]
            power=(fft[...,:768].square()+fft[...,769:1537].square())/9
            b=(power@bank).clamp_min(1.1920928955078125e-7).log()
            return b-b.mean(1,keepdim=True)
        x=torch.cat([fb(3,self.n.native_mel),fb(1,self.n.upper_mel).clamp(-10,10)],-1)
        ctx=self.n.spk_ft.context
        hid=ctx.encoder.spk_model._get_frame_level_feat(x)[-1].transpose(1,2)
        a=ctx.attenFuse
        proj=torch.stack([layer(hid[0]) for layer in a.Linear])
        att=a.multihead_attn
        kv=F.linear(proj,att.in_proj_weight[128:],att.in_proj_bias[128:])
        key,val=kv.chunk(2,-1)
        key=key.reshape(32,298,2,64).permute(0,2,3,1)
        val=val.reshape(32,298,2,64).permute(0,2,1,3)
        return (mag,key,val,*timbre(self.mag(sr,si)))

def layer(x,mods,pos):
    w=torch.stack([m[pos].weight[:,:,0].T for m in mods])
    b=torch.stack([m[pos].bias for m in mods])[:,None,:]
    return x@w+b

def norm(x,mods):
    w=torch.stack([m[0].weight for m in mods])[:,None,:]
    b=torch.stack([m[0].bias for m in mods])[:,None,:]
    return F.layer_norm(x,(x.shape[-1],),eps=mods[0][0].eps)*w+b

class Chunk(Spectra):
    def __init__(self,n,hops=1):
        super().__init__(n)
        self.t=hops

    def forward(self,wav,mag,k,v,rel,shape,energy,h,c,g):
        n=self.n
        t=self.t
        sr,lr,si,li=self.spectra(wav)
        low=self.mag(lr,li)
        spec=self.mag(sr,si)
        cue=n.spk_ft.tfmap.compute(mag,low)
        ri=torch.stack([lr,li,cue],1)
        layers=n.sep_model.subband_norm.BN
        pos=0
        parts=[]
        for first,end,bw in GROUPS:
            stop=pos+(end-first)*bw
            a=ri[0,:,pos:stop].reshape(3,end-first,bw,t).permute(1,3,0,2).reshape(end-first,t,3*bw)
            mods=layers[first:end]
            parts.append(layer(norm(a,mods),mods,1))
            pos=stop
        x=torch.cat(parts,0)
        ctx=n.spk_ft.context
        att=ctx.attenFuse.multihead_attn
        q=F.linear(x,att.in_proj_weight[:128],att.in_proj_bias[:128])
        q=q.reshape(32,t,2,64).transpose(1,2)
        a=((q*.125@k).softmax(-1)@v).transpose(1,2).reshape(32,t,128)
        x=x*ctx.fusionLayer.fc.linear(att.out_proj(a))
        hs=[];cs=[];taps=[]
        for i,m in enumerate(n.sep_model.separator.separation):
            b=m.band_rnn
            u=F.layer_norm(x,(128,),b.norm.weight,b.norm.bias,b.norm.eps)
            y,(hn,cn)=b.rnn(u,(h[i:i+1],c[i:i+1]))
            hs.append(hn);cs.append(cn)
            x=x+b.proj(y)
            x=m.band_comm(x.permute(1,2,0).contiguous()).permute(2,0,1)
            if i in (1,3):taps.append(x.mean(0,keepdim=True))
        masks=n.sep_model.band_masker.mask
        y=norm(x,masks)
        y=layer(y,masks,1).tanh()
        y=layer(y,masks,3).tanh()
        pieces=[]
        for first,end,bw in GROUPS:
            q=layer(y[first:end],masks[first:end],5).reshape(end-first,t,2,2,bw)
            pieces.append((q[:,:,0]*q[:,:,1].sigmoid()).permute(2,0,3,1).reshape(2,-1,t))
        mask=torch.cat(pieces,1)
        er=(lr*mask[0]-li*mask[1])*(3*n.output_gain)
        ei=(lr*mask[1]+li*mask[0])*(3*n.output_gain)
        hidden=x.transpose(1,2)[None]
        feat=n.features(spec,hidden,self.mag(er,ei))
        gain=n.gains(feat).transpose(1,2)
        extra=torch.cat([*taps,similarity(mag,low)],-1)
        j=n.joint
        raw=torch.cat([feat,extra],-1)
        u=j.project[0](((raw-j.mean)/j.std).clamp(-6,6))
        hi=(rel,shape,energy)
        f=torch.cat([features(spec,hi),contextual(spec,(mag,None,hi))],-1)
        z=F.silu(u+F.linear(f,j.profile_project))
        r,last=j.history(z,g)
        mask=1.06*torch.sigmoid(j.mask(torch.cat([z,r],-1))+F.linear(f,j.profile_mask)+2.8134107167600364)
        mask=mask.index_select(2,n.index40).transpose(1,2)
        correction=(1-n.response).clamp(0,1)*gain[:,:1]
        high=gain.repeat_interleave(64,dim=1)
        def combine(s,e):
            return (torch.cat([e+s[:,:257]*correction,s[:,257:]*high],1)*mask).transpose(1,2)
        frames=torch.cat([combine(sr,er),combine(si,ei)],-1)
        return frames,torch.cat(hs,0),torch.cat(cs,0),last

def main(hops,dest):
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic,QuantType
    from refseparate48_model import Corpus
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(37)
    path=OUT/'native48.pt'
    assert sha(path)=='930354295555d4647d93d838e64e211cac44f12af2404d437732db71341422c1'
    n=load_model(path,'cpu')
    enc=Enroll(n).eval()
    sep=Chunk(n,hops).eval()
    x,e,_,_=Corpus().batch(164,True)
    x=x[4:5];e=e[4:5]
    dest.mkdir(parents=True,exist_ok=True)
    names=['enroll48','chunk48_'+str(hops),'chunk48_int8_'+str(hops)]
    en,fp,quant=[dest/(s+'.onnx') for s in names]
    state=(torch.zeros(6,32,256),torch.zeros(6,32,256),torch.zeros(1,1,64))
    with torch.no_grad():
        ref=enc(e)
        win=F.pad(x,(768,768),mode='reflect')
        signals=[]
        def analysis(x):
            m=torch.fft.rfft(x.unfold(1,N,HOP))
            return torch.cat([m.real,m.imag],-1)
        def synthesis(y):
            return torch.fft.irfft(torch.complex(y[...,:769],y[...,769:]))*torch.hann_window(N)
        for start in range(0,251,hops):
            buf=F.pad(win[:,start*384:start*384+N+(hops-1)*384],(0,max(0,(start+hops-1)*384+N-win.shape[1])))
            buf=analysis(buf)
            if start==0:args=(buf,*ref,*state)
            y,*state=sep(buf,*ref,*state)
            signals.append(synthesis(y))
        frames=torch.cat(signals,1)[:,:251]
        def add(fr):return F.fold(fr.transpose(1,2),(1,97536),(1,N),stride=(1,HOP)).flatten()[768:-768]
        actual=add(frames)/add(torch.hann_window(N).square().expand_as(frames))
        orig=n(x,e)[0,0]
        print('native reference max',float((actual-orig).abs().max()),'relative rms',float((actual-orig).norm()/orig.norm()),flush=True)
        assert (actual-orig).norm()/orig.norm()<.003
        if not en.exists():
            torch.onnx.export(enc,(e,),en,input_names=['enroll'],output_names=PROFILE,opset_version=17,dynamo=False)
        torch.onnx.export(sep,args,fp,input_names=['wav',*PROFILE,*STATES],output_names=OUTPUT,opset_version=17,dynamo=False)
    quantize_dynamic(str(fp),str(quant),weight_type=QuantType.QInt8,op_types_to_quantize=['LSTM'])
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    session=lambda f:ort.InferenceSession(str(f),opt,providers=['CPUExecutionProvider'])
    data=session(en).run(None,{'enroll':e.numpy()})
    for f in (fp,quant):
        rt=session(f)
        def run():
            feed=dict(zip(PROFILE,data))
            feed.update({k:z.numpy() for k,z in zip(STATES,args[-3:])})
            out=[];times=[]
            for i in range(0,251,hops):
                buf=win[:,384*i:384*i+N+(hops-1)*384].numpy()
                width=N+(hops-1)*384
                if buf.shape[1]!=width:buf=np.pad(buf,((0,0),(0,width-buf.shape[1])))
                feed['wav']=analysis(torch.from_numpy(buf)).numpy()
                t=time.perf_counter();y,*st=rt.run(None,feed);times.append(1e3*(time.perf_counter()-t))
                feed.update(zip(STATES,st));out.append(y)
            return synthesis(torch.from_numpy(np.concatenate(out,1)[:,:251])),times
        fr,ms=run()
        output=add(fr)/add(torch.hann_window(N).square().expand_as(fr))
        diff=(output-orig).norm()/orig.norm()
        print(f.name,'relative rms',float(diff),'ms',np.percentile(ms[3:],[50,95,99,100]),'RTF',np.mean(ms[3:])/(hops*8),flush=True)
        assert np.isfinite(ms).all() and torch.isfinite(output).all()
        if f==fp:assert diff<.005
    print('exported',dest,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--hops',type=int,default=1);p.add_argument('--out',type=Path,default=Path('build/native48'))
    a=p.parse_args();main(a.hops,a.out)
