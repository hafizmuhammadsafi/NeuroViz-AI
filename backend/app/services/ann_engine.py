import numpy as np

ACTIVATIONS = {"relu", "sigmoid", "tanh", "leaky_relu"}
def activate(x, name):
    if name == "relu": return np.maximum(0, x)
    if name == "sigmoid": return 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    if name == "tanh": return np.tanh(x)
    if name == "leaky_relu": return np.where(x > 0, x, .01*x)
    raise ValueError("Unsupported activation")
def derivative(z, a, name):
    if name == "relu": return (z > 0).astype(float)
    if name == "sigmoid": return a*(1-a)
    if name == "tanh": return 1-a*a
    if name == "leaky_relu": return np.where(z > 0, 1, .01)

def build_network(sizes, activation="relu", seed=7):
    if len(sizes)<2 or any(int(s)<1 or int(s)>128 for s in sizes): raise ValueError("Layer sizes must be 1–128 and include input/output")
    if activation not in ACTIVATIONS: raise ValueError("Unsupported activation")
    rng=np.random.default_rng(seed)
    weights=[]; biases=[]
    for a,b in zip(sizes[:-1],sizes[1:]):
        weights.append(rng.normal(0, np.sqrt(2/a), (a,b)))
        biases.append(np.zeros((1,b)))
    return weights,biases

def trace_forward(x, sizes, activation="relu", seed=7):
    weights,biases=build_network(sizes,activation,seed)
    x=np.asarray(x,dtype=float).reshape(1,-1)
    if x.shape[1]!=sizes[0]: raise ValueError(f"Expected {sizes[0]} input values")
    stages=[{"name":"Input","type":"input","output":x.tolist(),"shape":list(x.shape)}]
    a=x
    for i,(w,b) in enumerate(zip(weights,biases)):
        z=a@w+b
        if i==len(weights)-1: out=z # output logits, softmax separately
        else: out=activate(z,activation)
        stages.append({"name":f"Layer {i+1}","type":"output" if i==len(weights)-1 else "hidden","z":z.tolist(),"output":out.tolist(),"shape":list(out.shape),"weights":w.tolist(),"biases":b.tolist(),"activation":"linear" if i==len(weights)-1 else activation})
        a=out
    logits=a[0]; e=np.exp(logits-logits.max()); probs=e/e.sum()
    return {"sizes":sizes,"activation":activation,"stages":stages,"logits":logits.tolist(),"probabilities":probs.tolist(),"predicted_index":int(probs.argmax())}

def train_demo(epochs=300, lr=.08, activation="tanh"):
    # Four-point XOR dataset, useful for a small transparent learning demonstration.
    X=np.array([[0,0],[0,1],[1,0],[1,1]],float); Y=np.array([[0],[1],[1],[0]],float)
    sizes=[2,8,1]; rng=np.random.default_rng(7)
    W=[rng.normal(0,.8,(2,8)),rng.normal(0,.8,(8,1))]; B=[np.zeros((1,8)),np.zeros((1,1))]
    def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-40,40)))
    losses=[]
    epochs=int(np.clip(epochs,1,2000)); lr=float(np.clip(lr,.0001,1))
    for epoch in range(epochs):
        z1=X@W[0]+B[0]; a1=activate(z1,activation)
        z2=a1@W[1]+B[1]; a2=sigmoid(z2)
        loss=float(np.mean((a2-Y)**2)); losses.append(loss)
        d2=2*(a2-Y)/len(X)*a2*(1-a2)
        dW2=a1.T@d2; dB2=d2.sum(axis=0,keepdims=True)
        d1=(d2@W[1].T)*derivative(z1,a1,activation)
        dW1=X.T@d1; dB1=d1.sum(axis=0,keepdims=True)
        W[0]-=lr*dW1; B[0]-=lr*dB1; W[1]-=lr*dW2; B[1]-=lr*dB2
    final=sigmoid(activate(X@W[0]+B[0],activation)@W[1]+B[1])
    return {"dataset":{"X":X.tolist(),"y":Y.tolist()},"predictions":final.flatten().tolist(),"loss_history":losses,"final_loss":losses[-1],"epochs":epochs,"learning_rate":lr,"architecture":sizes,"activation":activation}
