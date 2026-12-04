import json,pathlib
from common import ROOT,read
def main():
    data=[]
    for r in read(ROOT/'pipeline-smoke.json'):
        data.append(dict(r,router=read(ROOT/r['guard_document']),parent=read(ROOT/r['current_document']),seconds=r['guard_seconds'],baseline_seconds=r['current_seconds'],document=r['guard_document'],baseline_session_id=pathlib.Path(r['current_document']).stem))
    (ROOT/'pipeline-data.js').write_text('window.RADU_PIPELINE='+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+';\n')
if __name__=='__main__':main()
