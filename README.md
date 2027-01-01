# Calculus2_In_ML
Calculus 2 concepts in Machine Learning - Use Cases & Stress Tests.

This project will cover: 

* Integration Techniques (U-Sub) & Scaler
   
u-substitution and StandardScaler are both change-of-variables transformations, specifically linear rescalings when shifting and scaling continuous probability distributions or features.

$$u = \frac{x - \mu}{\sigma}$$

* Summation by Parts & Exponential Moving Average

Summation by parts is the discrete version of integration by parts. I use it to rewrite an EMA, whose weights form a geometric series, and apply it to smooth a noisy mini-batch MSE curve.

$$\text{EMA}_t = L_t - \sum_{\tau=1}^{t} (1-\alpha)^{t-\tau+1}\,(L_\tau - L_{\tau-1})$$

* Improper Integrals & Cross Entropy:

For a continuous variable with unbounded range, cross-entropy is an improper integral. 
On a real dataset we approximate it with an average.
While machine learning libraries compute discrete empirical averages over finite datasets, the theoretical expectation behind cross-entropy relies directly on improper integration.

$$H(p, q) = \mathbb{E}_{p}[-\log q(X)] = -\int_{-\infty}^{\infty} p(x) \log q(x)\,dx$$

  
* Taylor Series & XGBoost:

XGBoost uses a second-order Taylor approximation of the loss to compute leaf weights and split gains. I rebuild this by hand and compare it with the library.


$$f(x) = \sum_{n=0}^{\infty} \frac{1}{n!} \left.\left(\frac{d^n}{dx^n} f(x)\right)\right\vert{}_{x=a} (x - a)^n$$
