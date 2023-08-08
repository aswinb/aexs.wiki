
The idea behind this blog post is to introduce the pheonomenon of _adversarial examples_ (AEXs) in various artificial neural networks. While the phenomenon can be studied broadly as a problem of robustness/stability in any neural network, we will confine ourselves to those neural networks that perform classifications. In particular, we will pay attention to networks used in image classification problems. 

While there has been extraordinary progress in the development of various neural network architectures for specialized tasks, training techniques etc, there remain several phenomena about neural networks that are still in the realm of unexplained/not fully understood. The phenomenon of AEXs seem to be one of those. This is an active area of research and in a future post, I hope to delve into some of the proposals for how to think about these conceptually. But, for a first pass, we will try to understand what constitutes an AEX. 

# What is an adversarial example ?

Let us choose to embed our data of interest (images) in an ambient manifold $\mathcal{M} \simeq \mathbb{R}^D$. Say we are working with greyscale images of size $x \times y$ pixels where each pixel's intensity is encoded in a positive real number. So, $\mathcal{M} = (\mathbb{R}_+)^{xy}$.  Now, assume we are interested in classification of objects in the subspace of "natural images'' $\mathcal{I}$. The definition of $\mathcal{I}$ is somewhat vague : It is the set of images to which we humans assign some meaning.  
 It would be fascinating to know the exact geometry of $\mathcal{I}$ but this seems difficult. But, it seems reasonable to assume that $\mathcal{I}$ is a manifold of much smaller dimension than $\mathcal{M}$. We take the training data $\mathcal{D}$ to be a finite set of images chosen at random from the subspace $\mathcal{I}$. 
 
 Let us assume that there are non-intersecting regions in $\mathcal{I}$ that are labelled by class names $C_i$, $i=1,\ldots n$. The goal of the classification problem is to determine if some given image $x$ belongs in one of these classes $C_i$. 
 
 A neural network $\mathcal{N}(w_i \mid x)$ is trained using the images in $\mathcal{D}$. The weights $w_i$ are determined during training and $x \in \mathcal{M}$ is an arbitrary test datum. We can think of the trained network as a function on $\mathcal{M}$ that outputs a probability vector $p_i$, $i=0,\ldots,n$ 

$\mathcal{N} (w_a \mid x ) = p_i $

where $p_i$ denotes the probability that the vector $x$ lies in class $C_i$ for $i=1,\ldots,n$. We define $p_0$ to be the probability, according to the neural network, that $x \in \overline{\mathcal{I}} := \mathcal{M} \setminus \mathcal{I}$.    

Let us define 

$p_i(x) := \mathcal{N} (w_a \mid x ) $

Let us say have computed $p_i(x)$ for some particular test image using the trained network. Now, consider a "small" perturbation to $x \rightarrow x + \delta$ where $\delta$ is a perturbation image that is "small" in a suitable sense. 

We can now ask 

$p_i(x + \delta) = ? $

If we define $\delta p_i = p_i(x + \delta) - p_i(x) $, we can ask **is** $\mathbf{\delta p}$ **small** ?

**Adversarial examples** : These are perturbed images of the form $x + \delta$ for $\delta$ being small in some chosen metric* such that $\delta p_i$ is very large. The $\delta p_i$ is so large that the network believes that $x + \delta$ is a different class from $x$. We have $C_i(x + \delta) \neq C_i (x)$ ! 

(*) _Choice of metric_ : The choice of a metric on $\mathcal{N}$ to evaluate when two images are "close" or when a perturbation $\delta$ is small is a tricky issue. We do not know what the "natural'' metric on $\mathcal{I}$ is. There are various imperfect but useful substitutes. Some of the common ones that are used in algorithms are the $L_1,L_2, L_{\infty}$ norms on matrices. Other choices involve information theoretic measures like entropy. Assumptions about the geometry of $\mathcal{N}$ and the choice of the metric on $\mathcal{N}$ are important things to think about if we want to develop a conceptual understanding of why AEXs exist. But, that is for a later blog post. 

We will instead turn to examples. Take the MNIST dataset of handwritten digits depicted as images with 28x28 pixels and a simple neural network that classifies these images with reasonable accuracy. Below is an example of an adversarial example for such a network together with a plot of the probabilities as the size of the perturbation is varied. 


![](https://github.com/aswinb/ml/blob/main/FGM-example1.png)

In Fig (a), we see that the trained model is correctly classifying the image as a "2''. But, the model evaluates the perturbed image in Fig (b) to be a "9''.  The perturbed image does not really look like a "9'', a human would mostly likely still classify it as a "2''. That said, the perturbation (depicted in Fig(c)) is _not random_. It was picked to exploit a weakness of the trained model. The algorithm used to generate the above example is the Fast Gradient Sign Method (FGM) of  [Goodfellow et al](https://arxiv.org/abs/1412.6572).

# Generating AEXs

There are various strategies available for generating AEXs. 

The general idea is to pick a fixed test image $x$ and use the model $\mathcal{N}$ to learn how its loss function behaves in the neighbourhood of $x \in \mathcal{M}$. Find a direction in $\mathcal{M}$ along which the loss function is likely to change drastically, pick a $\delta$ in that direction and then pertub $x \rightarrow x + \delta$ till you have $C_i(x + \delta) \neq C_i (x)$ i.e. the model changes the classification label.

The different algorithms differ in terms of how they find the direction of $\delta$. They also differ depending on whether they are targeted/non-targeted, white-box/black-box etc. But, we will not delve into these in this blog post. We will just note that the algorithm used above is a white-box, non-targeted attact but it can be black-boxed and made targeted if needed. 

Note that it is entirely possible that two different methods of creating adversarial images produce two different perturbations $\delta_1, \delta_2$ for which $C_i(x+\delta_1) \neq C_i(x + \delta_2)$.  In the example below, the model assigns two different labels to the adversarial examples generated through Fast Gradient Sign Method (FGM) and Projected Gradient Descent (PGD). 

![](https://github.com/aswinb/ml/blob/main/PGD-FGM-example6.png)

To create and play with more such examples, it is convenient to use some existing python packages like cleverhans. This is available for Tensorflow, Pytorch or JAX. There is an [accompanying Jupyter notebook](https://github.com/aswinb/ml/blob/main/adversarial_examples_notebook.ipynb) (using Tensorflow) in which adversarial examples are created in a step-by-step fashion.  The above images were created using this notebook. 

# General Features

While a general theory explaning AEXs seems to be work-in-progress at the moment (there are many proposals, too many to list here), it appears that the following features seem to be common to all cases where AEXs occur : 

 * They are fairly generic in the sense that most popular image classification networks admit AEXs. In other words, these are not rare/hard-to-find.
 * Algorithms to create adversarial examples seem to work in a way that is agnostic to details of the neural network atleast when one is considering the popularly used networks for image classification. 
 *  The only known systematic way to improve the classifier seems to be _adversarial training_ which involves adding some adversarial examples to the training set. What exactly happens during adversarial training is worth a close look.  How many such adversarial examples do you need to add to the training set ? How do you measure improvement ? I will devote the next blog post to discussing some of these issues. 

 ([Part 2](https://github.com/aswinb/aexs/wiki/Adversarial-Examples-in-Neural-Networks-%E2%80%90-II)) 