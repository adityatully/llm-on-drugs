// One painted landscape. The weather comes from the words of the answer. It is a picture, not a measurement.
const FS=`precision highp float;uniform vec2 R;uniform float T;
uniform vec3 top,low,lit,shade,near,mist;uniform vec4 P;uniform vec3 sunp;
// P: cloud cover, rain, sun strength, contrast
float h(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
float fb(vec2 p){float a=.5,s=0.;for(int i=0;i<6;i++){s+=a*n(p);p=mat2(1.6,1.2,-1.2,1.6)*p+7.1;a*=.5;}return s;}
float rg(float x,float s){float a=.5,r=0.;vec2 p=vec2(x,s);for(int i=0;i<6;i++){r+=a*(1.-abs(2.*n(p)-1.));p=p*2.03+3.7;a*=.48;}return r;}
vec3 sky(vec2 u){vec3 c=mix(low,top,smoothstep(.25,1.,u.y));
 float d=distance(u,sunp.xy);c+=P.z*lit*(.42*exp(-d*d*11.)+.75*smoothstep(.055,.046,d));
 vec2 q=vec2(u.x*1.5,u.y*3.2);float w=fb(q+vec2(T*.02,0));float k=fb(q*1.25+w*1.6+vec2(T*.03,3.));
 float m=smoothstep(.78-P.x*.55,1.02-P.x*.42,k+.1*w);float light=smoothstep(.2,.75,fb(q*1.3+w*1.6+vec2(.12,-.16)+3.)+.25*(u.y-.5));
 vec3 cl=mix(shade,lit,light*(1.-.25*P.w)+.1);return mix(c,cl,m*.92);}
float ridge(float x,int i){ // height of each range, far to near
 if(i==0)return .40+.27*pow(rg(x*.85+2.2,1.3),1.7)-.05;if(i==1)return .36+.2*pow(rg(x*1.2+7.5,4.1),1.5)-.05;
 if(i==2)return .315+.14*rg(x*1.5+3.1,8.2)-.05;return .255+.1*fb(vec2(x*2.1+11.,2.))+.012*n(vec2(x*120.,1.));}
vec3 land(vec2 u){vec3 c=sky(u);
 for(int i=0;i<4;i++){float y=ridge(u.x,i),f=float(i)/3.;if(u.y<y){float e=.004;float sl=(ridge(u.x+e,i)-ridge(u.x-e,i))/(2.*e);
  float tex=fb(vec2(u.x*9.+f*5.+u.y*5.,u.y*16.));float li=clamp(.5-sl*.32*(sunp.x>.5*R.x/R.y?-1.:1.)+(tex-.5)*1.1,0.,1.);
  vec3 b=mix(mix(mist,near,.32+.5*f),near,f*f);b=mix(b,mix(b,lit,.5),li*(.55-.3*f));
  float snow=i==0?smoothstep(.47,.6,u.y+(tex-.5)*.16)*li:0.;b=mix(b,lit,snow*.75);
  float foot=smoothstep(y,y-.17,u.y)*(1.-f*.75);b=mix(b,mist,foot*.8);c=b;}}return c;}
void main(){vec2 u=gl_FragCoord.xy/R.y,u0=u;float ax=R.x/R.y;
 vec2 st=vec2(fb(u*vec2(38.,70.)),fb(u*vec2(60.,40.)+9.))-.5;u+=st*.0075; // brush edge
 float shore=.225+.006*n(vec2(u.x*9.,1.));vec3 c;
 if(u.y>shore)c=land(u);else{float d=shore-u.y;vec2 r=vec2(u.x+(n(vec2(u.x*5.,u.y*170.))-.5)*.05*(.3+d*5.),shore+d*1.5+.005);
  c=land(r);c=mix(c,mix(near,top,.35),.26+d*1.4);c+=lit*.07*smoothstep(.62,.8,n(vec2(u.x*7.,u.y*210.)));
  c=mix(c,mist,.5*smoothstep(.016,0.,d));}
 float bank=.128+.05*fb(vec2(u.x*2.4+1.,5.))-.03*exp(-pow((u.x-ax*.5)*1.5,2.));
 float gr=.018*n(vec2(u.x*210.,2.))*n(vec2(u.x*17.,8.));if(u.y<bank+gr)c=mix(near*.42,near*.62,fb(u*vec2(30.,60.)));
 float rn=0.;for(int i=0;i<3;i++){float z=float(i),a=(u0.x+u0.y*.16)*(150.+z*70.)+z*31.,id=floor(a),o=h(vec2(id,z+2.)),v=fract(u0.y*(3.2+z)+o*9.);rn+=step(.45,h(vec2(id,floor(u0.y*(3.2+z)+o*9.)+z)))*smoothstep(.34,.5,fract(a))*smoothstep(.66,.5,fract(a))*smoothstep(0.,.1,v)*smoothstep(.34,.1,v);}c=mix(c,lit,min(rn,1.)*P.y*.3);
 c*=.965+.07*fb(u*vec2(160.,190.));c*=1.-.16*pow(distance(gl_FragCoord.xy/R,vec2(.5,.56))*1.25,2.);
 c=mix(vec3(dot(c,vec3(.3,.59,.11))),c,1.03);gl_FragColor=vec4(c,1);}`
const x=s=>[1,3,5].map(i=>parseInt(s.slice(i,i+2),16)/255)
// top, low (horizon), lit, shade, near, mist, [cover, rain, sun, contrast], [sun x share, y], text
const W={
normal:['#7d8c9c','#c3c8c8','#dcdcd4','#95a0a9','#3a4a52','#b4bcbf',[.82,0,.0,.2],[.68,.7],'#1f2b35'],
euphoric:['#7fa9c0','#f3d9ae','#fff0cf','#d8c4b4','#3f5a4c','#e6d2b4',[.25,0,.75,.1],[.76,.54],'#22323c'],
hallucinogen:['#4b4b72','#cc9f9f','#d9aba5','#685f82','#3a3754','#b79cab',[.72,0,.0,.3],[.3,.58],'#fff6ea'],
stimulant:['#485c69','#a9b2a2','#b3b9a4','#617379','#2e4444','#a3b0a9',[.84,.8,.0,.4],[.72,.62],'#fff9ec'],
deliriant:['#222d38','#858a82','#a89a78','#333f4a','#1b272e','#6d7a7f',[.97,.6,.0,1],[.66,.5],'#fff5e2'],
placebo:['#86aebd','#dfe5da','#f8f5e8','#bccbce','#3f5b5d','#cbd8d5',[.2,0,.3,.1],[.79,.53],'#1e3039'],
rain:['#56657a','#a9aebb','#ccd0d6','#6b788a','#2b3847','#93a0ae',[.97,1,0,.5],[.6,.6],'#fff9ec']}
const cv=document.getElementById('c'),gl=cv.getContext('webgl',{preserveDrawingBuffer:true});let now,from,to,t0,raf
const flat=k=>{const w=W[k];return[...w.slice(0,6).flatMap(x),...w[6],...w[7]]}
if(gl){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,'attribute vec2 a;void main(){gl_Position=vec4(a,0,1);}'],[gl.FRAGMENT_SHADER,FS]]){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))console.error(gl.getShaderInfoLog(o));gl.attachShader(p,o)}
 gl.linkProgram(p);gl.useProgram(p);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.bindAttribLocation(p,0,'a');gl.vertexAttribPointer(gl.getAttribLocation(p,'a'),2,gl.FLOAT,false,0,0);cv.L=n=>gl.getUniformLocation(p,n)}
function paint(v,T=0,scale=1){if(!gl)return;const s=Math.min(devicePixelRatio,1.5)*scale;cv.width=innerWidth*s;cv.height=innerHeight*s;gl.viewport(0,0,cv.width,cv.height)
 gl.uniform2f(cv.L('R'),cv.width,cv.height);gl.uniform1f(cv.L('T'),T)
 ;['top','low','lit','shade','near','mist'].forEach((n,i)=>gl.uniform3fv(cv.L(n),v.slice(i*3,i*3+3)));gl.uniform4fv(cv.L('P'),v.slice(18,22));gl.uniform3f(cv.L('sunp'),v[22]*cv.width/cv.height,v[23],0);gl.drawArrays(gl.TRIANGLES,0,3)}
// The weather turns once, in 1.6 s, at half resolution. Then the picture is still and costs nothing.
function scene(k){document.body.style.setProperty('--t',W[k][8]);to=flat(k);cancelAnimationFrame(raf)
 if(!now||matchMedia('(prefers-reduced-motion:reduce)').matches){now=to;return paint(now)}
 from=now;t0=performance.now();const step=t=>{const q=Math.min(1,(t-t0)/1600),e=q*q*(3-2*q);now=from.map((a,i)=>a+(to[i]-a)*e);paint(now,0,q<1?.5:1);if(q<1)raf=requestAnimationFrame(step)};raf=requestAnimationFrame(step)}
addEventListener('resize',()=>now&&paint(now))
