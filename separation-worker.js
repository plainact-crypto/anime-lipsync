import separate from 'https://esm.sh/@audio/neural-separate@0.7.1?target=es2022';
function envelope(channels,rate){
 const hop=Math.max(1,Math.round(rate*.04)),n=Math.ceil(channels[0].length/hop),rms=new Float32Array(n),bass=new Float32Array(n);let low=0,alpha=1-Math.exp(-2*Math.PI*150/rate);
 for(let i=0;i<n;i++){let sum=0,bs=0,k=0;for(let j=i*hop;j<Math.min((i+1)*hop,channels[0].length);j++){let v=0,power=0;for(let ch of channels){v+=ch[j];power+=ch[j]*ch[j]}v/=channels.length;low+=alpha*(v-low);sum+=power/channels.length;bs+=low*low;k++}rms[i]=Math.sqrt(sum/Math.max(1,k));bass[i]=Math.sqrt(bs/Math.max(1,k))}
 return {rms,bass,step:hop/rate};
}
self.onmessage=async({data:m})=>{try{let result=await separate(m.channels,{sampleRate:m.rate,model:m.model,device:m.device,wasmPaths:'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/',progress:({chunk,totalChunks})=>self.postMessage({type:'progress',chunk,totalChunks})});let tracks={};for(let name of ['dialogue','music','effects']){let ch=result.stems[name];if(!ch?.length)throw Error('Missing '+name+' stem');tracks[name]={channels:ch,env:envelope(ch,result.sampleRate||m.rate)}}self.postMessage({type:'done',tracks,rate:result.sampleRate||m.rate});}catch(e){self.postMessage({type:'error',message:String(e?.message||e)})}};
