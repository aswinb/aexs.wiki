In this post, I will pick up things from where I left off in [part 1](https://github.com/aswinb/aexs/wiki/Adversarial-Examples-in-Neural-Networks) where I discussed what constitutes an adversarial example and some simple examples in the context of a classifier network for the MNIST dataset. The existence of these AEXs seems troubling if your intended application requires your network to be robust. So, what can be done to improve the robustness of an image classifier to adversarial perturbations ? 

There has been a lot of work on the subject with various groups proposing defense and attack mechanisms. One important takeaway appears to be that, for the class of classifiers in question, the only systematic method that improves adversarial robustness is _adversarial training_. This involves adding a few data points to the collection training data $\mathcal{D} \subset \mathcal{M}$ that consist of pairs $(a(x),y)$ where $a(x)$ is an adversarial perturbation of a training image $x$ and $y$ is the label for the unperturbed image $x$. 


One can, ofcourse, go ahead and do this for every training image $x$ and then re-train the model with these data points. This is called _adversarial training_ . The hope is that this would improve the robustness of the model. Let us go ahead and do one epoch of adversarial training on our digit classifier and then check its performance on adversarial perturbations. 

First, let us note here the performance of the model after six epochs of usual training : 



And now, we perform one epoch of adversarial training. After this, the performance metrics are :


As expected, we see that the model is now more robust ie it is harder for the FGM to fool the model. BUT, notice that the performance of the model on the "clean" test images has degraded! 

Let us run one more epoch of adversarial training to make sure this is not some kind of accident. 


So, we do see this pattern continuing here. 

In fact, this is an empirical observation that has been made widely in the literature : There appears to be a trade-off between _accuracy_ (on clean/original test images) and _robustness_  (on adversarial test images).  

Let us pause for a moment and think about what this means. A priori (ie before we train the classifier), there should be no difference (from the point of view of the network) between what humans would call a "clean" image and an "adversarial image". But, after a few epochs of traditional training, the network seems to have developed differing responses to these two categories.  

 1. First, the training forces the network to change its decision boundaries such that they classify the clean images correctly. But, there is a caveat : These networks are not robust to adversarial perturbations. 
 2. Second, if we improve adversarial robustness with a few rounds of adversarial training, we do get improved robustness but the performance on "clean" images is degraded. 

Some have argued that this accuracy vs robustness trade-off is inevitable and is something we have to live with.  There are also arguments that certain choices that are are often made during training are potentially culpable. If the latter view is correct, then we might hope that robust classifiers exist (generically) and a modified training regime might land us on a more robust classifier. 

**Measuring Progress**




**A surprising observation!** 

 


