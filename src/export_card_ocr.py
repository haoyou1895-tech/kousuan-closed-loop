from locked_run import *
sys.path.insert(0,str(out/'tools'))
from phase3_rec_probe import paddle,Recognizer
import paddle2onnx
paddle.set_device('cpu')
for name in runs:
 f=out/Path(name).name
 model=Recognizer()
 model.set_state_dict(paddle.load(str(Path('models')/name/weights[1])))
 model.eval()
 paddle.onnx.export(model,str(f),input_spec=[paddle.static.InputSpec([None,3,48,320],'float32','image')],opset_version=14)
 print(name,flush=True)
