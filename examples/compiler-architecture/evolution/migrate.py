"""Optional: ONNX 1.18.0, NumPy 1.26.4 and ONNX Runtime 1.22.0 CPU."""
import numpy as np
import onnx
from onnx import checker, helper, TensorProto, version_converter
import onnxruntime as ort


def model(shape, version, axis):
    def tensor(name):
        return helper.make_tensor_value_info(name,TensorProto.FLOAT,shape)
    graph = helper.make_graph([helper.make_node("Softmax",["x"],["y"],axis=axis)],
                              "axis",[tensor("x")],[tensor("y")])
    return helper.make_model(graph,opset_imports=[helper.make_opsetid("",version)],ir_version=8)


def invoke(graph, x):
    checker.check_model(graph,full_check=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(graph.SerializeToString(),opts,providers=["CPUExecutionProvider"])
    return sess.run(["y"],{"x":x})[0]


def trial(shape, axis):
    old = model(shape,11,axis)
    relabeled = model(shape,13,axis)
    adapted = version_converter.convert_version(old,13)
    x = np.zeros(shape,dtype=np.float32)
    rows = [invoke(g,x) for g in (old,relabeled,adapted)]
    print(shape, "axis",axis,"first",*(float(y.flat[0]) for y in rows))
    print("  adapter", [(n.op_type,[(a.name,a.i) for a in n.attribute]) for n in adapted.graph.node])
    assert np.array_equal(rows[0],rows[2])
    # Keep the signed axis on the model. Normalize only the oracle's subscript.
    a = axis % len(shape)
    assert np.array_equal(rows[0],rows[1]) == (np.prod(shape[a+1:])==1)
    # Nonuniform input, too. A tolerance test does not prove bitwise equivalence.
    data = np.arange(x.size,dtype=np.float32).reshape(shape)
    np.testing.assert_allclose(invoke(old,data),invoke(adapted,data),rtol=1e-6,atol=0)


if __name__ == "__main__":
    print(onnx.__version__,ort.__version__,np.__version__)
    for shape in ([2,2],[1,2,2],[1,1,2],[1,2,1]):
        trial(shape,1)
    trial([1,2,2],2)
    trial([1,2,2],-1)
