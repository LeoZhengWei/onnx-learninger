import re
from onnx import TensorProto

reg = re.compile('^[0-9A-Z_]+$')

values = {}
for att in sorted(dir(TensorProto)):
    if att in {'DESCRIPTOR'}:
        continue
    if reg.match(att):
        values[getattr(TensorProto, att)] = att

for i, att in sorted(values.items()):
    si = str(i)
    if len(si) == 1:
        si = ' ' + si
    print(f'{si}: onnx.TensorProto.{att}')