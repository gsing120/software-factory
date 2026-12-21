"""Clean-room procedural GLSL ES 3.00 materials for human/classroom/Bedrock VFX.

Inspiration verified 2026-12-21: gokayfem/glsl-studies, MIT, 2253 stars,
commit fbd8580b87b6b29578f3a4a0f9249128a7de64c9. No upstream shader code,
previews, or assets are copied here; these are original implementations of
standard procedural techniques (value noise, fbm, weave, strand, fresnel).
If upstream code is ever vendored, retain its MIT copyright/permission notice.
"""
from __future__ import annotations
import hashlib, json, re

COMMON = r"""
precision highp float;
uniform float u_time; uniform vec2 u_res; uniform float u_param;
out vec4 fragColor;
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float v=0.,a=.5;for(int i=0;i<5;i++){v+=a*noise(p);p=p*2.03+11.7;a*=.5;}return v;}
float fres(vec2 uv){float r=length(uv-.5)*2.;return pow(clamp(r,0.,1.),3.);}
vec3 tonemap(vec3 c){return c/(c+.72)*1.28;}
"""

BODIES = {
"skin": r"""
void main(){vec2 uv=gl_FragCoord.xy/u_res;vec2 p=uv*vec2(18.,24.);
 float pores=smoothstep(.72,.95,noise(p*7.))*.08;
 float veins=smoothstep(.46,.5,abs(fbm(p*.7)-.5))*.12;
 float blush=exp(-pow(length((uv-vec2(.5,.42))*vec2(1.4,2.)),2.)*5.);
 vec3 base=mix(vec3(.72,.43,.32),vec3(.92,.62,.48),fbm(p));
 base+=vec3(.16,.03,.02)*blush; base-=pores; base+=vec3(.05,0,.08)*veins;
 float sss=pow(1.-abs(uv.x-.5)*2.,2.)*(.35+.65*u_param);
 base+=vec3(.45,.10,.05)*sss*.35; base+=vec3(1.,.85,.7)*fres(uv)*.18;
 fragColor=vec4(tonemap(base),1.);}""",
"cloth": r"""
void main(){vec2 uv=gl_FragCoord.xy/u_res;vec2 p=uv*vec2(90.,90.);
 float warp=sin(p.x*3.14159), weft=sin(p.y*3.14159);
 float weave=.5+.28*warp*weft+.12*sin((p.x+p.y)*.7+u_time*.4);
 float fold=.75+.25*sin(uv.x*18.+fbm(uv*5.)*4.);
 vec3 base=mix(vec3(.08,.22,.38),vec3(.16,.42,.62),weave)*fold;
 base+=vec3(.9)*pow(max(0.,warp*weft),8.)*.08*(0.5+u_param);
 fragColor=vec4(tonemap(base),1.);}""",
"hair": r"""
void main(){vec2 uv=gl_FragCoord.xy/u_res;
 float strands=sin((uv.x*260.+fbm(uv*vec2(8.,2.))*36.+sin(uv.y*9.)*3.));
 float fine=noise(vec2(uv.x*420.,uv.y*18.));
 float shine=exp(-pow((uv.y-.62-.12*sin(uv.x*6.28))*4.5,2.));
 vec3 base=mix(vec3(.05,.025,.015),vec3(.32,.16,.07),.5+.5*strands);
 base*=.65+.5*fine; base+=vec3(1.,.75,.45)*shine*(.25+.55*u_param);
 fragColor=vec4(tonemap(base),1.);}""",
"organ": r"""
void main(){vec2 uv=gl_FragCoord.xy/u_res;vec2 c=uv-.5;c.x*=u_res.x/u_res.y;
 float pulse=1.+.035*sin(u_time*6.2831);
 float d=length(c*vec2(1.15,1.45)/pulse);
 float body=smoothstep(.42,.36,d);
 float vessels=smoothstep(.035,.0,abs(sin(atan(c.y,c.x)*7.+fbm(uv*9.)*7.)*d*2.2-.18));
 float wet=pow(max(0.,1.-length(c-vec2(-.12,.16))*2.4),6.);
 vec3 tissue=mix(vec3(.38,.04,.06),vec3(.78,.16,.18),fbm(uv*12.));
 tissue+=vec3(.25,.02,.03)*vessels; tissue+=vec3(1.,.9,.85)*wet*(.3+.7*u_param);
 vec3 bg=mix(vec3(.02,.04,.07),vec3(.07,.12,.18),uv.y);
 fragColor=vec4(tonemap(mix(bg,tissue,body)),1.);}""",
"fog": r"""
void main(){vec2 uv=gl_FragCoord.xy/u_res;
 float n=fbm(uv*vec2(5.,3.)+vec2(u_time*.05,-u_time*.02));
 float n2=fbm(uv*vec2(11.,6.)-vec2(u_time*.08,0.));
 float density=smoothstep(.25,.85,n*.65+n2*.45)*(1.-uv.y*.55);
 vec3 col=mix(vec3(.05,.09,.14),vec3(.75,.84,.92),density);
 col+=vec3(.2,.45,.7)*pow(density,3.)*u_param;
 fragColor=vec4(tonemap(col),1.);}""",
"light": r"""
void main(){vec2 uv=gl_FragCoord.xy/u_res;vec2 c=uv-vec2(.5,.58);c.x*=u_res.x/u_res.y;
 float rays=pow(abs(sin(atan(c.y,c.x)*9.+u_time*.25)),18.);
 float core=exp(-length(c)*7.); float halo=exp(-length(c)*2.6);
 vec3 col=vec3(.015,.03,.06)+vec3(1.,.72,.35)*(core*1.6+halo*.35);
 col+=vec3(.35,.65,1.)*rays*halo*(.3+.7*u_param);
 col+=vec3(1.)*smoothstep(.012,.0,abs(c.y))*exp(-abs(c.x)*3.)*.5;
 fragColor=vec4(tonemap(col),1.);}""",
"mechanical": r"""
void main(){vec2 uv=gl_FragCoord.xy/u_res;vec2 c=uv-.5;c.x*=u_res.x/u_res.y;
 float r=length(c); float a=atan(c.y,c.x)+u_time*.35;
 float teeth=smoothstep(.32,.34,r)*smoothstep(.46,.43,r)*step(.45,fract(a*4.775));
 float ring=smoothstep(.34,.32,r)*smoothstep(.20,.22,r);
 float holes=step(.055,length(vec2(cos(a*6.)*.27,sin(a*6.)*.27)-c*0.)) ;
 float brushed=.75+.25*noise(vec2(a*40.,r*180.));
 vec3 metal=vec3(.55,.62,.70)*brushed;
 metal+=vec3(.1,.55,.9)*smoothstep(.02,.0,abs(r-.37))*(.4+.6*u_param);
 vec3 col=mix(vec3(.025,.04,.06),metal,max(teeth,ring));
 col+=vec3(1.,.55,.15)*smoothstep(.05,.045,r);
 fragColor=vec4(tonemap(col),1.);}""",
}

USES = {
 "skin":"human face/body SSS pore blush detail",
 "cloth":"character garments, hoodie weave, tear strain tint input",
 "hair":"groom strand shine, classroom character hair cards",
 "organ":"Bedrock heart/lung/kidney hero organ, pulse wet specular",
 "fog":"classroom atmosphere, mechanism reveal, depth cue",
 "light":"Iron-Man classroom practicals, god-ray accent, payoff flash",
 "mechanical":"robotic arms, gears, platform machinery, Distractor Chamber",
}

def shader(name:str)->str:
    if name not in BODIES: raise KeyError(name)
    return "#version 300 es\n// Bedrock clean-room procedural material: "+name+"\n"+COMMON+BODIES[name]+"\n"

def manifest()->dict:
    out={}
    for n in BODIES:
        s=shader(n)
        out[n]={"use":USES[n],"bytes":len(s.encode()),"lines":s.count("\n")+1,
                "sha256":hashlib.sha256(s.encode()).hexdigest(),
                "noise_calls":len(re.findall(r"\b(?:noise|fbm)\(",s)),
                "loops":len(re.findall(r"\bfor\s*\(",s))}
    return out

def validate()->list[str]:
    errs=[]
    for n in BODIES:
        s=shader(n)
        for token in ("#version 300 es","precision highp float;","out vec4 fragColor;","void main()"):
            if token not in s: errs.append(f"{n} missing {token}")
        if s.count("{")!=s.count("}"): errs.append(f"{n} brace mismatch")
        if "gokayfem" in s: errs.append(f"{n} contains upstream name in shader")
    return errs

if __name__=="__main__":
    print(json.dumps({"errors":validate(),"materials":manifest()},indent=2))
