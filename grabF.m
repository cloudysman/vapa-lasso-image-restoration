function F = grabF(x, gKernel, noisy, lambda)
% GRABF  Cost mapping for LASSO image restoration
%   F(x) = B^T(Bx - y) + lambda * sign(x)
%   where B = convolution with gKernel, B^T = correlation with gKernel
%
%   Input:
%       x       - 2D image (same size as noisy)
%       gKernel - Gaussian blur kernel
%       noisy   - observed noisy image
%       lambda  - L1 regularization parameter
%
%   Output:
%       F       - gradient of objective function

F = imfilter(imfilter(x, gKernel, 'conv', 'symmetric') - noisy, gKernel, 'corr', 'symmetric') ...
           + lambda * sign(x);

end
