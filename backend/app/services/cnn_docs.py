"""Predefined beginner-friendly explanations for each stage (no external LLM needed)."""

def _d(purpose, explain, math, learns, analogy):
    return dict(purpose=purpose, explain=explain, math=math, learns=learns, analogy=analogy)

_RES = ("Each stage has 2 residual BasicBlocks. Two 3x3 convolutions (with BatchNorm and ReLU) form the main path F(x), "
        "while a shortcut carries x around them; the two results are added. When the shape changes, the shortcut is a "
        "1x1 convolution with stride 2 plus BatchNorm.")
_RESM = "y = ReLU( F(x) + shortcut(x) ),  F(x) = BN(Conv3x3(ReLU(BN(Conv3x3(x)))))"
_RESL = "Convolution weights that detect increasingly complex patterns (textures, then parts, then object-like shapes)."
_RESA = "Like proofreading: the block only has to learn the correction F(x) to a text it already has."

LAYER_DOCS = {
    "input": _d("Receive the picture you uploaded.",
                "A photo is a grid of pixels; each pixel stores red, green and blue brightness (0-255).",
                "Image of shape H x W x 3.", "Nothing is learned here.",
                "Handing a photograph to a person before they start looking at it."),
    "preprocess": _d("Convert the photo into exactly the format ResNet18 was trained on.",
                     "The image is converted to RGB, resized so the shorter side is 256 px, cropped to the central 224x224, "
                     "scaled to 0-1 and normalised with the ImageNet mean and standard deviation.",
                     "x' = (x/255 - mean) / std per colour channel. Output shape [1, 3, 224, 224].",
                     "Nothing is learned; these are fixed rules.",
                     "Resizing and colour-correcting a photo to match the examples the model studied."),
    "conv1": _d("Detect simple patterns such as edges, colours and textures.",
                "64 small 7x7 filters slide across the image. Each filter produces one feature map that lights up where its pattern appears.",
                "out[k,y,x] = sum_c sum_i sum_j W[k,c,i,j] * in[c, 2y+i-3, 2x+j-3]   (stride 2, padding 3, no bias)",
                "The filter weights were learned from 1.28 million ImageNet photos. First-layer filters usually become edge and colour detectors.",
                "64 stencils, each hunting for one tiny pattern across the whole picture."),
    "bn1": _d("Keep activations at a stable scale so training is fast and reliable.",
              "For each channel the values are shifted and scaled to roughly zero mean and unit variance, then rescaled by learned gamma and beta. "
              "In inference mode it uses the running statistics saved during training.",
              "y = gamma * (x - mean_running) / sqrt(var_running + eps) + beta",
              "gamma and beta per channel (128 learned numbers) plus running mean/variance gathered during training.",
              "Putting every student's marks on the same scale before comparing them."),
    "relu": _d("Add non-linearity so the network can learn complex patterns.",
               "Every negative value becomes 0; positive values pass unchanged. Without it, stacked convolutions would collapse into one linear operation.",
               "ReLU(x) = max(0, x)", "No parameters.", "A gate that only lets positive evidence through."),
    "maxpool": _d("Shrink the feature maps and keep the strongest responses.",
                  "A 3x3 window moves with stride 2 and keeps only the largest value in each window, halving height and width "
                  "and making features tolerant to small shifts.",
                  "out[y,x] = max of the 3x3 window starting at (2y-1, 2x-1)   (padding 1)", "No parameters.",
                  "Summarising each neighbourhood by its loudest voice."),
    "layer1": _d("Refine low-level features at 56x56 resolution (64 channels).", _RES, _RESM, _RESL, _RESA),
    "layer2": _d("Combine features into parts at 28x28 resolution (128 channels).", _RES, _RESM, _RESL, _RESA),
    "layer3": _d("Build richer part-and-shape features at 14x14 resolution (256 channels).", _RES, _RESM, _RESL, _RESA),
    "layer4": _d("Form high-level, object-like features at 7x7 resolution (512 channels).", _RES, _RESM, _RESL, _RESA),
    "avgpool": _d("Collapse each 7x7 feature map into a single number.",
                  "The average of every channel's 7x7 map becomes one value, giving a 512-number vector that summarises the whole image.",
                  "v[c] = (1/49) * sum_y sum_x map[c,y,x]      [1,512,7,7] -> [1,512,1,1]", "No parameters.",
                  "Averaging every student's scores to get one grade per subject."),
    "fc": _d("Turn the 512 features into one score (logit) per ImageNet class.",
             "Each of the 1000 classes has its own weight vector over the 512 features; the score says how well the features match that class.",
             "logit[k] = sum_i W[k,i] * v[i] + b[k]     (W is 1000 x 512)",
             "513,000 weights and biases learned from labelled images.", "A panel of 1000 judges, each scoring the image for their own category."),
    "softmax": _d("Convert logits into scores that add up to 1.",
                  "Larger logits get larger shares. The result ranks the classes, but these scores are not guaranteed to be calibrated probabilities.",
                  "p[k] = exp(logit[k]) / sum_j exp(logit[j])", "No parameters.", "Turning raw votes into percentages."),
}
