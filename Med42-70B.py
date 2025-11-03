#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Notebook-friendly 版本：
讀取 CSV → 用 Med42-70B 判斷是否有 aneurysm → 輸出 CSV
"""

import os
import re
import time
import json
import pandas as pd
from typing import List, Tuple
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import GenerationConfig

MODEL_ID = "m42-health/Llama3-Med42-70B"

gen_config = {
    "max_new_tokens": 64,
    "temperature": 0.1,
    "top_p": 0.9,
    "repetition_penalty": 1.05,
}

def fail(msg: str):
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(1)

# 1) 載入 tokenizer（失敗就中斷）
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
except Exception as e:
    fail(f"Tokenizer 載入失敗：{e}")

# 類型防呆
if isinstance(tokenizer, dict):
    fail("取得到的是 dict 而非 tokenizer 物件。請確認模型倉庫是否為 Transformers 格式。")

# 2) 檢查/處理 pad_token
added_pad = False
if getattr(tokenizer, "pad_token_id", None) is None:
    if getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        added_pad = True

# 3) 驗證 bos_token_id（沒有就中斷）
bos_id = getattr(tokenizer, "bos_token_id", None)
if bos_id is None:
    fail("tokenizer 缺少 bos_token_id；模型/權重可能不相容或檔案不完整。")

# 4) 載入 model（失敗就中斷）
try:

    os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype="auto",
    )
except Exception as e:
    fail(f"Model 載入失敗：{e}")

# pad_token 若是新加的，需要調整 embedding 尺寸
if added_pad:
    model.resize_token_embeddings(len(tokenizer))

# 5) 交叉驗證 model.config 的 bos_token_id
model_bos = getattr(getattr(model, "config", None), "bos_token_id", None)
if model_bos is None:
    fail("model.config 缺少 bos_token_id；請確認模型設定或改用支援的版本。")
if model_bos != bos_id:
    fail(f"tokenizer.bos_token_id({bos_id}) 與 model.config.bos_token_id({model_bos}) 不一致。")

print(f"[OK] 模型與 tokenizer 載入完成；bos_token_id = {bos_id}")

# =========================
# 1) Prompt 設定
# =========================
SYSTEM_PROMPT = (
    "You are a clinical information extraction assistant. "
    "Given a radiology/clinical report, decide if it indicates an aneurysm is present.\n"
    "When analyzing the report, consider both cerebral (intracranial) aneurysms and other common forms.\n"
    "Also account for common English abbreviations like 'AN', 'IA' (intracranial aneurysm), "
    "'IAA' (intracranial arterial aneurysm).\n"
    "Special rules:\n"
    "1. The abbreviation 'AAA' must always be directly translated and interpreted as the word 'aneurysm'.\n"
    "2. If the report includes 'S/P', interpret it as postoperative status. "
    "If in a postoperative (S/P) status the report still describes aneurysm disease condition, "
    "or describes postoperative recovery status related to aneurysm, classify as 'has aneurysm'.\n"
    "3. Otherwise, any direct mention of aneurysm, AN, IA, or IAA should be treated as 'has aneurysm'.\n"
    "Return a STRICT JSON object with keys: `label` and `confidence`.\n"
    "`label` MUST be either `has aneurysm` or `no aneurysm`.\n"
    "`confidence` MUST be a number in [0,1].\n"
    "If the report is blank, default to `no aneurysm` with confidence 0.9.\n"
)

FEW_SHOTS = [  
    {
        "report": "No evidence of aortic dissection or aneurysm. ",
        "json": {"label": "no aneurysm", "confidence": 0.96},
    },  
    {
        "report": "1. Infrarenal abdominal aortic aneurysm, treated by stent-graft without endo-leak.  2. Cardiomegaly with hepatic congestion.  3. Hepatic cysts and right renal cyst.  4. Suspected spondylolithesis of L4 on L5. Spondylosis and scoliosis of thoracolumbar spine.",
        "json": {"label": "has aneurysm", "confidence": 0.96},
    },
     {
        "report": "> No image evidence of bowel loop active bleeding or hematoma accumulation inside is noted.   > A big diverticulum at 3rd portion duodenum is noted.  > Two small cysts at S6 of liver.     Suggest clinical correlation. ",
        "json": {"label": "no aneurysm", "confidence": 0.96},
    },
    {
        "report": "Subrenal AAA, S/P- stent-graft deployment.  No endoleak and good distal run-off to bilateral femoral arteries.  Suspicious hemangioma of liver; Advise US correlation.",
        "json": {"label": "has aneurysm", "confidence": 0.96},
    },
    {
        "report": "Abdominal aortic aneurysm in the infrarenal level with maximal diameter measuring about 3.6-cm.",
        "json": {"label": "has aneurysm", "confidence": 0.96},
    }, 
    {
        "report": "1. No aortic dissection.  2. Atherosclerosis and CAD. ",
        "json": {"label": "no aneurysm", "confidence": 0.96},
    },   
    {
        "report": "Compatibe with AAA s/p stent grafting with endoleak.   * A 4-cm fluid density collection in the right femoral artery. no interval change.",
        "json": {"label": "has aneurysm", "confidence": 0.96},
    },
    {
        "report": "No aortic dissection.  Left renal stones. ",
        "json": {"label": "no aneurysm", "confidence": 0.96},
    },
    {
        "report": "Ultrasound demonstrates a 4.5 cm abdominal aortic aneurysm (AAA).",
        "json": {"label": "has aneurysm", "confidence": 0.96},
    },
    {
        "report": "1. No abdominal aortic aneurysm.  2. Distal CBD obstruction is favored probably due to radiolucent stone or even neoplasm. Recommend further evaluation with ERCP or MRCP.  3. Calcified sludge in the gall bladder.  4. A hemangioma in the S5 of liver.   ",
        "json": {"label": "no aneurysm", "confidence": 0.96},
    },
    {
        "report": "Atherosclerosis with AAA and occlusion of right common iliac artery, Leriche syndrome.  Coronary heart disease.  Atrophy of kidneys with significant narrowing of right renal artery and occlusion of the proximal segment of left renal artery.  Significant narrowing of the orifice of IMA with collateral from SMA.  COPD.  Small area of inflammatory change in apical segment of RUL.",
        "json": {"label": "has aneurysm", "confidence": 0.96},
    },    
]

USER_PROMPT_TEMPLATE = (
    "REPORT:\n{report}\n\n"
    "Answer in STRICT JSON with keys exactly `label` and `confidence`."
)

JSON_PATTERN = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


def build_prompt(text: str) -> str:
    shots = []
    for ex in FEW_SHOTS:
        shots.append(
            f"Example REPORT:\n{ex['report']}\nExpected JSON:\n{json.dumps(ex['json'], ensure_ascii=False)}\n"
        )
    fewshot_block = "\n".join(shots)
    user_block = USER_PROMPT_TEMPLATE.format(report=text if isinstance(text, str) else "")
    return f"{SYSTEM_PROMPT}\n{fewshot_block}\n{user_block}"


def parse_llm_json(s: str) -> Tuple[str, float, str]:
    raw = s.strip()
    match = JSON_PATTERN.search(raw)
    if not match:
        return "not match", 0.0, raw
    try:
        js = json.loads(match.group(0))
        label = js.get("label", "").strip().lower()
        conf = float(js.get("confidence", 0.5))
        if "aneurysm" in label and "no" not in label:
            label = "has aneurysm"
        else:
            label = "no aneurysm"
        conf = max(0.0, min(1.0, conf))
        return label, conf, raw
    except Exception:
        return "Exception", 0.0, raw


# =========================
# 2) 呼叫本地模型
# =========================
def call_local_inference(prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

 
    outputs = model.generate(**inputs, max_new_tokens=40)
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    )


# =========================
# 3) 主流程 Function
# =========================
def read_csv_any_encoding(path: str) -> pd.DataFrame:
    encodings = ["big5", "cp950", "utf-8", "utf-8-sig", "latin1"]
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[INFO] Loaded CSV with encoding: {enc}")
            return df
        except Exception:
            continue
    raise ValueError("CSV 無法讀取，請檢查編碼或檔案。")


def run_inference_on_reports(
    texts: List[str],
    rate_limit_per_sec: float = 0.5,
) -> List[Tuple[str, float, str]]:
    results = []
    for t in tqdm(texts, desc="Med42-70B inference"):
        prompt = build_prompt(t)
        try:
            raw = call_local_inference(prompt)
            label, conf, raw_out = parse_llm_json(raw)
        except Exception as e:
            label, conf, raw_out = ("no aneurysm", 0.5, f"[ERROR] {e}")
        results.append((label, conf, raw_out))
        time.sleep(1.0 / max(1e-6, rate_limit_per_sec))
    return results


def run_pipeline(
    csv_path="_RIS2.csv",
    text_col="TEXTVALUE",
    output_path="RIS_with_aneurysm_med42_70b.csv",
    rate=0.5,
):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found")
    df = read_csv_any_encoding(csv_path)
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found. Got: {df.columns}")

    texts = df[text_col].fillna("").astype(str).tolist()
    preds = run_inference_on_reports(texts, rate_limit_per_sec=rate)

    df["aneurysm_label"] = [p[0] for p in preds]
    df["aneurysm_conf"] = [p[1] for p in preds]
    df["raw_llm_output"] = [p[2] for p in preds]

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved results to {output_path}")
    return df


# =========================
# 4) Notebook 用法示例
# =========================
    df_out = run_pipeline(csv_path="_RIS.CSV", text_col="TEXTVALUE")
    df_out.head()


# In[2]:


df_out = run_pipeline(csv_path="_RIS.CSV", text_col="TEXTVALUE")


# In[3]:


df_out.head()


# In[ ]:




