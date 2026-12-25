"""Place the script's moving parts and load volumes on the generated chassis."""
from model import *
def xyz(y,z,x=0):return f'{x:.4f} {y:.4f} {z:.4f}'
for k,v in V.items():
    if role(k)=='bus':continue
    lines=v['script']
    for i,line in enumerate(lines):
        joint='_JOINT' in line
        style,a,b,ax,r,w,bn,c,y,h=plan(k,joint)
        t=2.17*r+.129+(.191 if joint and "_sa" in k else 0);l=a+.043;u=c-.069;mid=(l+u)/2
        if line=='$DUMPER_DECK_PIVOT':lines[i+1:i+3]=['deck',xyz(t-.095,l+.073)]
        if line=='$MIXER_DRUM':lines[i+1:i+4]=['drum',xyz(t+.863,u-.369),xyz(t+1.584,l+.365)]
        if line.startswith('$CRANE_DYNAMIC'):lines[i]='$CRANE_DYNAMIC crane_dynamic.nmf '+xyz(t+.207,mid)
        if line.startswith('$CARGOVEHICLE_VISUALIZATION'):
            assert lines[i+1].startswith('min ') and lines[i+2].startswith('max ')
            lines[i+1]='min '+xyz(t+.013,u-.091,.102-w)
            lines[i+2]='max '+xyz(t+.013,l+.091,w-.102)
        if line.startswith('$RESOURCE_VISUALIZATION'):
            if k=='sk_2629_timber_trailer' and joint and lines[i+6]!='max':lines[i+6:i+6]=['max','0 2.5 -0.4','1.1 2.5 1.5']
            assert lines[i+1]=='rotation' and lines[i+3]=='min' and lines[i+6]=='max',(k,lines[i:i+10])
            for j in [4,7]:
                x,dy,z=map(float,lines[i+j].split())
                lines[i+j]=xyz(t+.016+(0 if j==4 else min(.84,max(.01,dy-float(lines[i+4].split()[1])))),mid)
                sx,sy,sz=map(float,lines[i+j+1].split())
                lines[i+j+1]=f'{min(w-.099,sx):.4f} {sy:.4f} {min(sz,(u-l)*.39):.4f}'
Path(__file__).with_name('pack.json').write_text(json.dumps(P,indent=2,ensure_ascii=False)+'\n')
