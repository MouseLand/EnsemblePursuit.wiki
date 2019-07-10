Here we investigate the effectiveness of the Ensemble Pursuit algorithm to recover ensembles from simulated data where the ground truth is known by design.

We simulated synthetic data to see how well ensemble pursuit recovered the original sparse weights $U$. The synthetic data consisted of 25 sparse components $U$ with 50 weights each, which represent the neural weights, projected onto 200 dense components $V$ with 200 time points. The weights of $U$ were non-zero with a probability of 25\% and these non-zero weights were drawn from a Gaussian distribution with mean 2 and standard deviation 1. All the elements of $V$ were drawn from a Gaussian distribution of mean 0 and standard deviation 1. We define $X_\text{synthetic} = UV^\top$. We zscored the matrix prior to fitting the model. We ran ensemble pursuit on this dataset with 25 components and compared the $U_\text{EP}$ to the original $U$.

Here are the three top recovered $u$ vectors from $U$. The first component is a giant component that puts weights on all the neurons.

 ![](https://github.com/mariakesa/EnsemblePursuit/blob/master/Figures/Us.png)

This can be explained by the large correlations between neurons in the correlation matrix.

![](https://github.com/mariakesa/EnsemblePursuit/blob/master/Figures/neuron_correlations.png)


We found that the correlation between these matrices was XXX, suggesting that the weights were sufficiently recovered. 