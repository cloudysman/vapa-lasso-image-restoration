%% main_VAPA.m
%  VAPA for LASSO Image Restoration - Parameter Search & Visualization
%  Based on: Trang, Tu, Anh (2026) - CNSNS Paper 81
%  
%  Required files: grabF.m, f.m, run_VAPA.m
%  Required images: Bird.png, Di_Ana_jpg.jpeg (same folder)

clc; clear; close all;

fprintf('=================================================================\n');
fprintf('VAPA for LASSO Image Restoration (Trang et al., CNSNS 2026)\n');
fprintf('=================================================================\n');

%% ===== 1. Load image & create degraded version =====
[filename, pathname] = uigetfile( ...
    {'*.jpg;*.png;*.bmp;*.tif','Image Files (*.jpg, *.png, *.bmp, *.tif)'}, ...
    'Select test image');
if isequal(filename, 0)
    disp('No image selected. Using default Bird.png');
    img = im2double(imread('Bird.png'));
else
    img = im2double(imread(fullfile(pathname, filename)));
end

% Convert to grayscale if RGB
if size(img, 3) == 3
    img = rgb2gray(img);
end

[hang, cot] = size(img);
img_double  = img(:);
n = length(img_double);
k2 = 255;

fprintf('Image size: %d x %d\n', hang, cot);

% Gaussian kernel (9x9, sigma=4)
gKernel = fspecial('gaussian', [9 9], 4);

% Degrade: blur + Gaussian noise
blurred = imfilter(img, gKernel, 'conv', 'symmetric');
rng(42);  % reproducible
noisy = imnoise(blurred, 'gaussian', 0, 0.01);

x_noisy = noisy(:);
noisy_MSE  = (1/n) * norm(img_double - x_noisy)^2;
noisy_PSNR = 10 * log10(k2^2 / noisy_MSE);
noisy_SSIM = ssim(img, noisy);

fprintf('Degraded: PSNR = %.2f dB, SSIM = %.4f\n', noisy_PSNR, noisy_SSIM);

%% ===== 2. Parameter Grid Search =====
fprintf('\n--- Parameter Search ---\n');

alpha_vals   = [0.0005, 0.001, 0.005];
beta_vals    = [0.0005, 0.001, 0.005];
lambda_k_vals = [0.005, 0.01, 0.015];
lam_vals     = [0.0005, 0.001];

% Total combinations
total = length(alpha_vals) * length(beta_vals) * length(lambda_k_vals) * length(lam_vals);
fprintf('Testing %d parameter combinations...\n', total);

% Preallocate results table
res_table = zeros(total, 8);  % [alpha, beta, lambda_k, lam, PSNR, SSIM, iters, time]
idx = 0;

tic_all = tic;
for ia = 1:length(alpha_vals)
    for ib = 1:length(beta_vals)
        for il = 1:length(lambda_k_vals)
            for ilam = 1:length(lam_vals)
                idx = idx + 1;
                
                params.alpha_k  = alpha_vals(ia);
                params.beta_k   = beta_vals(ib);
                params.lambda_k = lambda_k_vals(il);
                params.lam      = lam_vals(ilam);
                
                try
                    result = run_VAPA(img, noisy, gKernel, params, 60, 1e-4);
                    res_table(idx, :) = [params.alpha_k, params.beta_k, ...
                        params.lambda_k, params.lam, ...
                        result.psnr, result.ssim_val, result.iters, result.elapsed];
                catch ME
                    res_table(idx, :) = [params.alpha_k, params.beta_k, ...
                        params.lambda_k, params.lam, 0, 0, 0, 0];
                end
                
                if mod(idx, 10) == 0
                    fprintf('  %d/%d done (%.1fs)\n', idx, total, toc(tic_all));
                end
            end
        end
    end
end

% Sort by PSNR (column 5) descending
[~, sort_idx] = sort(res_table(:, 5), 'descend');
res_table = res_table(sort_idx, :);

% Display top 15
fprintf('\nTOP 15 RESULTS:\n');
fprintf('%-3s %-8s %-8s %-8s %-8s %-9s %-8s %-4s\n', ...
    '#', 'alpha', 'beta', 'lk', 'lam', 'PSNR', 'SSIM', 'Iter');
fprintf('%s\n', repmat('-', 1, 58));
for i = 1:min(15, size(res_table, 1))
    fprintf('%-3d %-8.4f %-8.4f %-8.4f %-8.4f %-9.2f %-8.4f %-4d\n', ...
        i, res_table(i, 1:7));
end

%% ===== 3. Best Parameters =====
best_alpha  = res_table(1, 1);
best_beta   = res_table(1, 2);
best_lk     = res_table(1, 3);
best_lam    = res_table(1, 4);

fprintf('\n=================================================================\n');
fprintf('BEST PARAMETERS:\n');
fprintf('  alpha_k  = %.4f\n', best_alpha);
fprintf('  beta_k   = %.4f\n', best_beta);
fprintf('  lambda_k = %.4f\n', best_lk);
fprintf('  lam (L1) = %.4f\n', best_lam);
fprintf('=================================================================\n');

%% ===== 4. Final Run with Best Params =====
best_params.alpha_k  = best_alpha;
best_params.beta_k   = best_beta;
best_params.lambda_k = best_lk;
best_params.lam      = best_lam;

fprintf('\n--- Final Run: Selected Image (maxIter=100) ---\n');
result_final = run_VAPA(img, noisy, gKernel, best_params, 100, 1e-4);
fprintf('  PSNR = %.4f dB\n', result_final.psnr);
fprintf('  SSIM = %.6f\n', result_final.ssim_val);
fprintf('  Time = %.3f s\n', result_final.elapsed);
fprintf('  Iters = %d\n', result_final.iters);

%% ===== 5. Visualization =====
figure('Position', [100 100 1200 500]);
sgtitle('VAPA Algorithm - LASSO Image Restoration (Trang et al., CNSNS 2026)', ...
    'FontSize', 14, 'FontWeight', 'bold');

subplot(1, 3, 1);
imshow(img); 
title('Original Image');

subplot(1, 3, 2);
imshow(noisy);
title(sprintf('Gaussian blur + noise\nPSNR=%.2f, SSIM=%.4f', noisy_PSNR, noisy_SSIM));

subplot(1, 3, 3);
imshow(result_final.recovered);
title(sprintf('VAPA Recovered\nPSNR=%.2f, SSIM=%.4f', result_final.psnr, result_final.ssim_val));

% Convergence plot
figure('Position', [100 650 600 400]);
semilogy(result_final.errors, 'b-', 'LineWidth', 1.5);
xlabel('Iteration');
ylabel('Relative Error');
title(sprintf('VAPA Convergence\n\\alpha=%.4f, \\beta=%.4f, \\lambda_k=%.4f, \\lambda=%.4f', ...
    best_alpha, best_beta, best_lk, best_lam));
grid on;

% Parameter sensitivity: PSNR bar chart of top configs
figure('Position', [750 650 600 400]);
bar(res_table(1:min(15, end), 5), 'FaceColor', [0.3 0.5 0.8]);
xlabel('Configuration Rank');
ylabel('PSNR (dB)');
title('Top 15 Configurations by PSNR');
grid on;

fprintf('\n=== ALL DONE ===\n');
