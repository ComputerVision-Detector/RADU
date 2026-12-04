"""Private verification server; session/export writes stay in this run."""
from pathlib import Path
import sys
sys.path.insert(0,'/home/user/Desktop/RADU')
from src.web.backend import app
import uvicorn

root=Path(__file__).resolve().parent
app.OUT=root/'sessions';app.OUT.mkdir(exist_ok=True)
app.VERSIONS=app.OUT/'versions';app.VERSIONS.mkdir(exist_ok=True)
app.EXPORTS=root/'exports';app.EXPORTS.mkdir(exist_ok=True)
uvicorn.run(app.app,host='127.0.0.1',port=18084,log_level='info')
