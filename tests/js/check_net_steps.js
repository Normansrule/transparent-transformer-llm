const fs=require('fs');const root=process.argv[2];
const w={};new Function('window',fs.readFileSync(root+'/web/public/js/netmath.js','utf8'))(w);const N=w.NETMATH;
const rows=fs.readFileSync(root+'/data/iris.csv','utf8').trim().split('\n').slice(1).map(l=>{const c=l.split(',');return {x:c.slice(0,4).map(Number),y:+c[4],split:c[5]}});
const D=N.standardize(rows);const R=JSON.parse(fs.readFileSync(root+'/artifacts/net_steps.json'));
let worst=0;const cmp=(a,b)=>{if(Array.isArray(a))a.forEach((v,i)=>cmp(v,b[i]));else worst=Math.max(worst,Math.abs(a-b));};
const P0=N.init();cmp(P0.W1,R.init.W1);cmp(P0.b3,R.init.b3);cmp(D.mean,R.mean);
const X=D.train.x,Y=D.train.y,Xt=D.test.x,Yt=D.test.y,e=R.example;
for(const k in R.runs){const acts=k.split('-'),r=R.runs[k];
 const F=N.forward(P0,X[e],acts),g=N.backward(P0,F,Y[e],acts);cmp(F.p[0],r.p);cmp(N.loss(F,Y[e]),r.loss);cmp(g.W1,r.gW1);cmp(g.b3,r.gb3);
 cmp(N.loss(N.forward(N.step(P0,g,R.lr_gd),X[e],acts),Y[e]),r.loss_after);
 const G=N.gd(P0,X,Y,acts,R.lr_gd,R.epochs);cmp(G.curve,r.gd);const S=N.sgd(P0,X,Y,acts,R.lr_sgd,R.epochs,R.batch);cmp(S.curve,r.sgd);cmp(S.mb.slice(0,15),r.mb_first);
 if(S.mb.length!==r.mb_count)throw 'count';cmp(N.accuracy(G.P,Xt,Yt,acts),r.acc_gd);cmp(N.accuracy(S.P,Xt,Yt,acts),r.acc_sgd);}
console.log(JSON.stringify({worst}));
