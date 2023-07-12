
The idea behind this blog post is to introduce the pheonomenon of ``adversarial examples'' (AEXs) in various artificial neural networks. While the phenomenon can be studied broadly as a problem of robustness/stability in any neural network, we will confine ourselves to those neural networks that perform classifications. In particular, we will pay attention to networks used in image classification problems. 

While there has been extraordinary progress in the development of various neural network architectures for specialized tasks, training techniques etc, there remain several phenomena about neural networks that are still in the realm of unexplained/not fully understood. The phenomenon of AEXs seem to be one of those. This is an active area of research and in a future post, I hope to delve into some of the proposals for how to think about these conceptually. But, for a first pass, we will try to understand what constitutes an AEX. 

# What is an adversarial example ?

Let us choose to embed our data of interest (images) in an ambient manifold $\mathcal{M} \simeq \mathbb{R}^D$. Say we are working with greyscale images of size $x \times y$ pixels where each pixel's intensity is encoded in a positive real number. So, $\mathcal{M} = (\mathbb{R}_+)^{xy}$.  Now, assume we are interested in classification of objects in the subspace of ``natural images'' $\mathcal{I}$. The definition of $\mathcal{I}$ is somewhat vague : It is the set of images to which we humans assign some meaning.  
 It would be fascinating to know the exact geometry of $\mathcal{I}$ but this seems difficult. But, it seems reasonable to assume that $\mathcal{I}$ is a manifold of much smaller dimension than $\mathcal{M}$. We take the training data $\mathcal{D}$ to be a finite set of images chosen at random from the subspace $\mathcal{I}$. 
 
 Let us assume that there are non-intersecting regions in $\mathcal{I}$ that are labelled by class names $C_i$, $i=1,\ldots n$. The goal of the classification problem is to determine if some given image $x$ belongs in one of these classes $C_i$. 
 
 A neural network $\mathcal{N}(w_i \mid x)$ is trained using the images in $\mathcal{D}$. The weights $w_i$ are determined during training and $x \in \mathcal{M}$ is an arbitrary test datum. We can think of the trained network as a function on $\mathcal{M}$ that outputs a probability vector $p_i$, $i=0,\ldots,n$ 

$\mathcal{N} (w_a \mid x ) = p_i $

where $p_i$ denotes the probability that the vector $x$ lies in class $C_i$ for $i=1,\ldots,n$. We define $p_0 $ to be the probability, according to the NN, that $x \in \overline{\mathcal{I}} := \mathcal{M} \setminus \mathcal{I}$.    

Let us define 

$p_i(x) := \mathcal{N} (w_a \mid x ) $

Let us say have computed $p_i(x)$ for some particular test image using the trained network. Now, consider a ``small" perturbation to $x \rightarrow x + \delta  $ where $\delta $ is a perturbation image that is ``small" in a suitable sense. 

We can now ask 

$p_i(x + \delta) = ? $

If we define $\delta p_i = p_i(x + \delta) - p_i(x) $, we can ask \textbf{is} $\mathbf{\delta p}$ \textbf{small} ?

**Adversarial examples** : These are perturbed images of the form $x + \delta$ for $\delta$ being small in some chosen metric* such that $\delta p_i$ is very large. The $\delta p_i$ is so large that the network believes that $x + \delta$ is a different class from $x$ : $C_i(x + \delta) \neq C_i (x) $ ! 

* **Choice of metric** : The choice of a metric on $\mathcal{N}$ to evaluate when two images are ``close" or when a perturbation $\delta$ is small is a tricky issue. We do not know what the ``natural'' metric on $\mathcal{I}$ is. There are various imperfect but useful substitutes. Some of the common ones that are used in algorithms are the $L_1,L_2, L_{\infty}$ norms on matrices. Other choices involve information theoretic measures like entropy. Assumptions about the geometry of $\mathcal{N}$ and the choice of the metric on $\mathcal{N}$ are important things to think about if we want to develop a conceptual understanding of why AEXs exist. But, that is for a later blog post. 

We will instead turn to examples. Take the MNIST dataset of handwritten digits depicted as images with 28x28 pixels and a simple neural network that classifies these images with reasonable accuracy. Below is an example of an adversarial example for such a network together with a plot of the probabilities as the size of the perturbation is varied. 


![](https://github.com/aswinb/ml/blob/main/FGM-example1.png)


![](https://github.com/aswinb/ml/blob/main/PGD-FGM-example6.png)
