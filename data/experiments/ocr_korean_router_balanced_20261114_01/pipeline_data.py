import json
from common import ROOT,read
def main():
    data=[dict(r,**{m:read(ROOT/r['documents'][m]) for m in ['current','previous','new']}) for r in read(ROOT/'pipeline-smoke.json')]
    (ROOT/'pipeline-data.js').write_text('window.RADU_PIPELINE='+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+';\n')
if __name__=='__main__':main()
