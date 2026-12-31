# Calculus2_In_ML
Calculus 2 concepts in Machine Learning - Use Cases & Stress Tests.

This project will cover: 

* Integration Techniques (U-Sub) & Scaler
   
u-substitution and StandardScaler are both change-of-variables transformations, specifically linear rescalings when shifting and scaling continuous probability distributions or features.

$$u = \frac{x - \mu}{\sigma}$$

* Integration Techniques (Integration By Parts) & Smoothing Kernels

In calculus, and machine learning, this technique is the mathematical engine behind randomized smoothing, and Gaussian filtering. 
When you convolve a jagged signal or loss curve f(x) with a smooth kernel , IBP allows you to compute the smoothed gradient without ever differentiating the noisy data directly.

$$\int u\,dv = uv - \int v\,du$$

* Improper Integrals & Cross Entropy:

Continuous cross-entropy is defined as an improper integral whenever the underlying probability distributions have unbounded domains where predicted probabilities approach zero.
While machine learning libraries compute discrete empirical averages over finite datasets, the theoretical expectation behind cross-entropy relies directly on improper integration.

$$H(p, q) = \mathbb{E}_{p}[-\log q(X)] = -\int_{-\infty}^{\infty} p(x) \log q(x)\,dx$$

  
* Sequences & Series (especially Taylor & Geometric Series):
    The single most important part of Calc 2 for ML to understand second-order approximations (like in XGBoost) and discounted rewards in Reinforcement Learning.
