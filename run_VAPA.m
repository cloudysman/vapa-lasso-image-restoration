function result = run_VAPA(img, noisy, gKernel, params, maxIter, tol)
% RUN_VAPA  Viscosity-Projection Algorithm (Algorithm 3.1)
%   Based on: Trang, Tu, Anh (2026) - CNSNS
%
%   Input:
%       img      - original image (double, [0,1])
%       noisy    - degraded image (double, [0,1])
%       gKernel  - Gaussian blur kernel
%       params   - struct with fields: alpha_k, beta_k, lambda_k, lam
%       maxIter  - max iterations (default 100)
%       tol      - convergence tolerance (default 1e-4)
%
%   Output:
%       result   - struct with fields: recovered, psnr, ssim_val, mse,
%                  elapsed, iters, errors, params

if nargin < 5, maxIter = 100; end
if nargin < 6, tol = 1e-4; end

alpha_k  = params.alpha_k;
beta_k   = params.beta_k;
lambda_k = params.lambda_k;
lam      = params.lam;

img_double = img(:);
n = length(img_double);
k2 = 255;

% Initialize (as in paper: x0 = original image)
x0  = img_double;
xk0 = x0;
xk  = x0;

tic;
errors = zeros(maxIter, 1);
final_iter = maxIter;

for k = 1:maxIter
    % Step 1: Inertial extrapolation
    wk = xk + alpha_k * (xk - xk0);
    
    % Evaluate F(wk)
    Fwk0 = grabF(reshape(wk, size(noisy)), gKernel, noisy, lam);
    Fwk  = Fwk0(:);
    
    % Approximation projection: yk = wk - lambda_k * F(wk)
    yk = wk - lambda_k * Fwk;
    
    % Evaluate F(yk)
    Fyk0 = grabF(reshape(yk, size(noisy)), gKernel, noisy, lam);
    Fyk  = Fyk0(:);
    
    % Step 2: Viscosity + Tseng update
    % zk = yk - lambda_k * (F(yk) - F(wk))
    % x^{k+1} = beta_k * f(xk) + (1 - beta_k) * zk
    x_new = beta_k * f(xk) + (1 - beta_k) * (yk - lambda_k * (Fyk - Fwk));
    
    % Project onto D = [0, 1]^n
    xk1 = min(max(x_new, 0), 1);
    
    % Convergence check
    err = norm(xk1 - xk0) / (norm(xk0) + 1e-16);
    errors(k) = err;
    
    if err < tol
        final_iter = k;
        break;
    end
    
    % Update
    xk0 = xk;
    xk  = xk1;
end

elapsed = toc;
errors = errors(1:final_iter);

% Compute quality metrics
x_recovered = reshape(xk, size(noisy));
MSE_val  = (1/n) * norm(img_double - xk)^2;
PSNR_val = 10 * log10(k2^2 / MSE_val);
SSIM_val = ssim(img, x_recovered);

% Pack results
result.recovered = x_recovered;
result.psnr      = PSNR_val;
result.ssim_val  = SSIM_val;
result.mse       = MSE_val;
result.elapsed   = elapsed;
result.iters     = final_iter;
result.errors    = errors;
result.params    = params;

end
