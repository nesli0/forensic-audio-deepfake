import sys,glob,csv,json; sys.path.insert(0,".")
import numpy as np, torch
from pathlib import Path
from src.features import *; from src.models import *; from src.baseline import load_baseline,baseline_preprocessor
torch.set_num_threads(4)
F=sorted(glob.glob("data/custom_phone/real/*"))+sorted(glob.glob("data/custom_phone/fake/*")); W={p:load_audio(p) for p in F}
nm=lambda p:Path(p).name.replace("Yeni Kayıt ","yeni_").replace(".m4a.mp4","")
print("1) Orta 4 sn pencerede konusma orani (kare enerjisi, dosyanin en yuksek seviyesinin 30 dB altindan yuksek)")
for p,w in W.items():
    f=w[:len(w)//160*160].reshape(-1,160); e=20*np.log10(np.sqrt((f**2).mean(1))+1e-9); s=max(0,(len(w)-64000)//2)//160; act=e>e.max()-30
    print("   %-18s tum dosya %%%.0f | orta 4 sn %%%.0f"%(nm(p),100*act.mean(),100*act[s:s+400].mean()))
def col(path,k): r=list(csv.DictReader(open(path))); return np.array([int(x["label"]) for x in r]),np.array([float(x[k]) for x in r])
for g,cfgp in(("lab","config.yaml"),("mixed","config_mixed.yaml")):
    c=load_config(cfgp); P=WaveformPreprocessor.from_config(c); Fx=FeatureExtractor.from_config(c); cal=json.load(open(c["paths"]["results_dir"]+"/calibration.json"))["models"]; rd=c["paths"]["results_dir"]
    print("\n2) %s modelleri: puan (esik) | ITW gercek ve sahte dagilimindaki yuzdelik | 1 sn kaydirmali pencerelerde min-max"%g.upper())
    for k in MODEL_MODES:
        m=load_cnn_checkpoint(c["paths"][k+"_checkpoint"])[0]; y,z=col(rd+"/scores/in_the_wild.csv",k); t=cal[k]["threshold"]
        print("  ",k,"esik %.2f | ITW gercek medyan %.1f, sahte medyan %.1f"%(t,np.median(z[y==0]),np.median(z[y==1])))
        with torch.inference_mode():
            for p,w in W.items():
                v=m(torch.from_numpy(Fx(P(w))[None])).item(); win=[m(torch.from_numpy(Fx(P(w[s:s+64000]))[None])).item() for s in range(0,max(1,len(w)-64000+1),16000)]
                print("     %-18s %6.1f %s | ITW gercek %%%3.0f sahte %%%3.0f | pencere %.1f..%.1f"%(nm(p),v,"SAHTE " if v>=t else "gercek",100*(z[y==0]<v).mean(),100*(z[y==1]<v).mean(),min(win),max(win)))
c=load_config(); cal=json.load(open("results/calibration.json"))["models"]["baseline"]; b=load_baseline(c,"aasist",torch.device("cpu")); bp=baseline_preprocessor(c,"aasist")
y,z=col("results/scores/in_the_wild.csv","baseline"); y2,z2=col("results/scores/clean.csv","baseline")
print("\n3) AASIST (esik %.2f) | ASVspoof eval gercek medyan %.1f sahte %.1f | ITW gercek medyan %.1f sahte %.1f"%(cal["threshold"],np.median(z2[y2==0]),np.median(z2[y2==1]),np.median(z[y==0]),np.median(z[y==1])))
with torch.inference_mode():
    for p,w in W.items(): v=b.score(torch.from_numpy(bp(w))[None]).item(); print("     %-18s %6.2f %s | ITW gercek %%%3.0f sahte %%%3.0f"%(nm(p),v,"SAHTE " if v>=cal["threshold"] else "gercek",100*(z[y==0]<v).mean(),100*(z[y==1]<v).mean()))
