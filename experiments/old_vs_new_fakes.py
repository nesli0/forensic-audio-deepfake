import sys,glob,json,random; sys.path.insert(0,".")
import numpy as np, torch
from collections import defaultdict
from pathlib import Path
from src.features import *; from src.models import *; from src.dataset import load_asvspoof_manifests,load_mlaad_manifest,split_mlaad
from src.baseline import load_baseline,baseline_preprocessor
torch.set_num_threads(3); S=sys.argv[1] if len(sys.argv) > 1 else "data/tts"; random.seed(7)
ev=load_asvspoof_manifests("data/asvspoof2019")["eval"]; ml=split_mlaad(load_mlaad_manifest("data/mlaad_tiny"),2026)
G=defaultdict(list)
for a in("A07","A10","A16","A17","A19"): G["ASVspoof 2019 "+a].append([r.path for r in random.sample([r for r in ev if r.attack_id==a],20)])
G["ASVspoof 2019 gercek"].append([r.path for r in random.sample([r for r in ev if r.label==0],20)])
for t in("griffin_lim","microsoft_speecht5_tts","facebook_mms-tts-eng","suno_bark"):
    rs=[r for p in ml.values() for r in p if r.attack_id==t]; G["MLAAD "+t+(" (egitimde)" if any(r.attack_id==t for r in ml["train"]) else " (duyulmamis)")].append([r.path for r in random.sample(rs,20)])
G["Windows TTS (Zira)"].append(glob.glob(S+"/*.wav"))
G["Senin yeni kayitlarin"].append(sorted(glob.glob("data/custom_phone/real/*.mp4"))); G["Senin XTTS klonlarin"].append(sorted(glob.glob("data/custom_phone/fake/*.wav")))
M=[]
for g,cf in(("Temiz-B","config.yaml"),("Karma-B","config_mixed.yaml"),("Modern-B","config_modern.yaml")):
    c=load_config(cf); cal=json.load(open(c["paths"]["results_dir"]+"/calibration.json"))["models"]["model_b"]["threshold"] if g!="Modern-B" else 2.84
    M.append((g,load_cnn_checkpoint(c["paths"]["model_b_checkpoint"])[0],WaveformPreprocessor.from_config(c),FeatureExtractor.from_config(c),cal))
c=load_config(); b=load_baseline(c,"aasist",torch.device("cpu")); bp=baseline_preprocessor(c,"aasist"); bt=json.load(open("results/calibration.json"))["models"]["baseline"]["threshold"]
print("Her hucre: 'sahte' denen oran (%)")
print("%-38s %4s"%("ses grubu","adet")+"".join("%10s"%g for g,*_ in M)+"%10s"%"AASIST")
with torch.inference_mode():
    for n,(paths,) in G.items():
        W=[load_audio(p) for p in paths]; row=[]
        for g,m,P,F,t in M: row.append(100*np.mean([m(torch.from_numpy(F(P(w))[None])).item()>=t for w in W]))
        row.append(100*np.mean([b.score(torch.from_numpy(bp(w))[None]).item()>=bt for w in W]))
        print("%-38s %4d"%(n,len(W))+"".join("%9.0f%%"%v for v in row),flush=True)
