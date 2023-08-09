## Adversarial Training 

In this post, we will pick up things from [part 1](https://github.com/aswinb/aexs/wiki/Adversarial-Examples-in-Neural-Networks) where we discussed what constitutes an adversarial example and some simple examples in the context of a classifier network for the MNIST dataset. The existence of these AEXs seems troubling if your intended application requires your network to be robust. So, a natural question is what can be done to make an image classifier robust to adversarial perturbations ? 

There has been a lot of work on the subject with various groups proposing defense and attack mechanisms. One of the important takeaways is that, for the class of classifiers in question, the only systematic method that improves adversarial robustness is _adversarial training_. This involves adding a few data points to the training data $\mathcal{D} \subset \mathcal{M}$ that consist of pairs $(a(x),y)$ where $a(x)$ is an adversarial perturbation of a training image $x$ and $y$ is the original label in the training set corresponding to the unperturbed image $x$. 


One can, ofcourse, go ahead and do this for every training image $x$ and then re-train the model with these data points. This is called _adversarial training_ . The hope is that this would improve the robustness of the model. Let us go ahead and do one epoch of adversarial training on our digit classifier from part 1 and then check its performance on adversarial perturbations. 

First, let us note here the performance of the model after six epochs of usual training : 

* > test acc on clean examples (%): 98.950
* > test acc on FGM adversarial examples (%): 14.570
* > test acc on PGD adversarial examples (%): 1.080


And now, we perform two epochs of adversarial training using FGM AEXs. After this, the performance metrics are ([the notebook](https://github.com/aswinb/aexs/blob/main/adversarial_examples_notebook.ipynb) from part 1 can be used for adversarial training step by setting `adv_train=True` ) :

* > test acc on clean examples (%): 98.683
* > test acc on FGM adversarial examples (%): 64.803


As expected, we see that the model is now more robust ie it is harder for the FGM to fool the model. But, notice that the performance of the model on the clean test images has degraded a tiny bit.

Even for the images where FGM continues to "fool" the model, one can see that the decision boundary has been shifted further away from the original image. Here is an example of the FGM example before adversarial training : 

![](https://github.com/aswinb/aexs/blob/main/FGM-example9.png)

and here is the same example after two rounds of adversarial training with FGM examples : 

![](https://github.com/aswinb/aexs/blob/main/FGM-adv-trained9.png)

We can clearly see that the decision boundary between a "5" (the correct label for the clean image) and a "3" (the perturbed label) has moved further away. One needs a larger perturbation to flip the label. One can also see that the probability for the "5" is not falling off as rapidly as in the case before AT. This suggests that adversarial training _softens_ gradients of the class probabilities and possibly also of the loss function of the network. 

Let us run a few more epochs of adversarial training. After four epochs of FGM AT, we get the following metrics : 

* > test acc on clean examples (%): 98.610
* > test acc on FGM adversarial examples (%): 91.260

Robustness to FGM examples has improved considerably and the trend with reduced accuracy does seem to continue but the reduction in accuracy is quite small. Maybe we could live with this ? 

To be sure, let us also compute the accuracy on PGD examples after four rounds of adversarial training with FGM examples : 

* > test acc on PGD adversarial examples (%): 49.590

The accuracy on PGD examples has improved but not quite as much as was the case with FGM examples. 

Instead of AT using FGM examples,  we could instead use PGD examples for training. Note that AEX generation via PGD takes much longer than FGM but yields perturbations that are "smaller" and more successful at fooling the classifier. 

After six epochs of clean training and four epochs of PGD AT (which takes a decent amount of time), we get the following performance metrics. 

* > test acc on clean examples (%): 94.050
* > test acc on FGM adversarial examples (%): 84.410
* > test acc on PGD adversarial examples (%): 80.410

We see that adversarial training using PGD examples seems to lead to a larger reduction in the accuracy on clean examples while improving robustness substantially for both methods of adversarial attacks. 

So, it seems like defending against the stronger attack (PGD) forces the accuracy on clean test examples to drop more substantially. 

## Accuracy vs Robustness ? 

From the performance metrics computed after adversarial training, we do see a pattern of reducing accuracy on clean test examples.

This empirical observation has been made widely in the literature. There appears to be a certain trade-off between _accuracy_ (on clean/original test images) and _robustness_  (on adversarial test images).  

Let us pause for a moment and think about what this means. A priori (ie before we train the classifier), there should be no difference (from the point of view of the network) between what humans would call a "clean" image and an "adversarial image". But, after a few epochs of traditional training, the network seems to have developed differing responses to these two categories.  

 1. First, the training forces the network to change its decision boundaries such that they classify the clean images correctly. But, there is a caveat : These networks are not robust to adversarial perturbations. 
 2. Second, if we improve adversarial robustness with a few rounds of adversarial training, we do get improved robustness but the performance on "clean" images is degraded. 

Some (like [Tsipras et al](https://arxiv.org/abs/1805.12152)) have argued that this accuracy vs robustness trade-off is inevitable and is something we have to live with.  There are also arguments in literature (like that of [Vardi et al](https://arxiv.org/abs/2202.04347)) that certain choices made during the training process are culpable. If the latter view is correct, we might hope that robust classifiers that don't compromise on accuracy do exist and a modified training regime might land us on such a classifier. 


## Counter training - A surprising observation!

Next, I will note a fascinating observation due to [Ilyas et al](https://arxiv.org/abs/1905.02175) about adversarial examples. Roughly speaking, they do the following : 

  1. Train a first model in the traditional way and general adversarial examples for this. Let us call this model $\mathcal{N}_1$. Check that the model is not robust to adversarial perturbations. 
  2. Now, take a second model (which has not been trained with any data) and train it with the adversarial data of the first model. In other words, the training data for the second model $\mathcal{D}_2$ consists _only_ of pairs $(a(x),\mathcal{N}_1(x))$ where $x$ in image in the clean training data $\mathcal{D}_1$. Let us call this step _counter training_ since its effects will turn out to be counter-intuitive and to also differentiate it from adversarial training. 
  3. Test the second model $\mathcal{N}_2$ on both test images and adversarial versions of test images. 

Now, a priori, you might not expect the above training to do anything useful with the second model. But, here is the surprise. The authors find that that the counter training actually _improves_ the second model's performance on the clean test images !  

This suggests that the perturbed label from the first model $\mathcal{N}_1(x)$ carries enough information to improve the second model even while being wrong almost 80% of the time!  Now, the degree of accuracy reached through _counter training_ remains lower than the kind of accuracy you can achieve by just using the clean training data. To get an idea, you can use the [accompanying Python notebook](https://github.com/aswinb/aexs/blob/main/counter_training.ipynb) to perform counter training in the case of the MNIST dataset. 

I will document here the kind of accuracy figures that one gets after a few rounds of _counter training_ 

After one round : 

* > test acc on clean examples (%): 51.555 
* > test acc on FGM adversarial examples (%): 6.970

After three rounds : 

* >test acc on clean examples (%): 66.373
* >test acc on FGM adversarial examples (%): 5.690

After eight rounds : 

* > test acc on clean examples (%): 81.265
* > test acc on FGM adversarial examples (%): 6.242

After ten rounds : 

* > test acc on clean examples (%): 83.396
* > test acc on FGM adversarial examples (%): 7.331

We see that the performance on the clean test images have improved with every additional round of counter training. With ten rounds of counter training, we are getting an accuracy of 83% on the clean test set. Not as much as usual training but this is still quite surprising since we might not have expected counter training to improve the second model _at all_. 

The authors go on to hypothesize that the image classifiers learn both _robust_ and _non-robust_ features from training data. While adversarial perturbation obscures the robust features, it still has some _non-robust_ features (not obvious to the human eye) from which the network $\mathcal{N}_2$ is able to learn enough to do a more than decent job with the test images. They further argue that the tension between a human notion of robustness and a notion of robustness intrinsic to the data/network itself is the reason adversarial examples exist. 

[Shamir et al](https://arxiv.org/abs/2106.10151) have also proposed a theoretical framework called the _dimpled manifold model_ which attempts to explain this and other surprising properties of adversarial examples. I hope to discuss some of these proposals in more detail in subsequent posts. 