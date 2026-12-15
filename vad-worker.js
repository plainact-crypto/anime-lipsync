import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.mjs';
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
self.onmessage=async({data:{pcm}})=>{let session;try{
session=await ort.InferenceSession.create('https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.31/dist/silero_vad_v5.onnx',{executionProviders:['wasm']});
const n=Math.ceil(pcm.length/512),p=new Float32Array(n),rms=new Float32Array(n),bass=new Float32Array(n),mix=new Float32Array(n),fx=new Float32Array(n);
let state=new ort.Tensor('float32',new Float32Array(256),[2,1,128]),sr=new ort.Tensor('int64',BigInt64Array.of(16000n),[]),context=new Float32Array(64),low=0,prev=0;
for(let i=0;i<n;i++){let input=new Float32Array(576);input.set(context);input.set(pcm.subarray(i*512,(i+1)*512),64);context=input.slice(512);let result=await session.run({input:new ort.Tensor('float32',input,[1,576]),state,sr});state=result.stateN;p[i]=result.output.data[0];let sum=0,b=0,mid=0;for(let j=64;j<576;j++){let v=input[j];low+=.057*(v-low);sum+=v*v;b+=low*low;mid+=(v-low)**2}mix[i]=Math.sqrt(sum/512);bass[i]=Math.sqrt(b/512);rms[i]=Math.sqrt(mid/512);fx[i]=Math.max(0,mix[i]-prev);prev=.7*prev+.3*mix[i];if(i%32===0)self.postMessage({type:'progress',done:i,total:n});}
self.postMessage({type:'done',p,rms,bass,mix,fx,step:.032});
}catch(e){self.postMessage({type:'error',message:String(e.message||e)})}finally{if(session)await session.release()}};
