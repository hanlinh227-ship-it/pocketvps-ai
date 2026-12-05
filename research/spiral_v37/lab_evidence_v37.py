"""Prepare a public article evidence prompt using the real local tokenizer.
No conversation leaves the device; no model invocation or cache writes.
"""
import pathlib,sys,json,os,time
import evidence_v37 as e
ROOT=pathlib.Path("/workspace/data/lcqe")
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
from tokenizer_qwen4_lite import Qwen4TokenizerLite,chat_encoder
def main():
    tok=Qwen4TokenizerLite(ROOT/"weights-v23/tokenizer")
    enc=chat_encoder(tok)
    def render(ms):
        return enc.render_tokens(ms,tools=[],add_generation_prompt=True,reasoning_effort="off",preserve_thinking=True)
    # Fixed public title only. On network failure use a clearly labeled local
    # synthetic response to test the tokenizer budget, not a fetched source.
    try:
        source=e.fetch_public("Machine learning","en")
        origin="live_public_article"
    except Exception as ex:
        source=dict(url="https://en.wikipedia.org/wiki/Machine_learning",body="Machine learning uses data to fit predictive models. "*30)
        origin="synthetic_budget_fixture_network_unavailable"
        error=type(ex).__name__
    result=e.prepare("Summarize the public evidence about machine learning.",source,tok,render)
    r={k:v for k,v in result.items() if k!="messages"};r["evidence_origin"]=origin;r["network_success"]=origin=="live_public_article"
    if not r["network_success"]:r["network_error_type"]=error
    r["model_invoked"]=False;r["production_enabled"]=False
    p=ROOT/"weights-v37/evidence-report.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(r,indent=2));os.chmod(tmp,0o600);os.replace(tmp,p)
    print("V37_EVIDENCE",json.dumps(r),flush=True)
if __name__=="__main__":main()
