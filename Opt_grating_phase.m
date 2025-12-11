clear;close all;
clc;

%% Grating Init
grt_l = 3;  % 相位突变点对数
grt_n = 2;  % 感兴趣的衍射级次, (2*grt_n + 1)对应目标等光强点数(分束比)
grt_spd = 1000;  % 采样点个数
grt_dc = 0.99;  % 预期总衍射效率

%% Optimizer Init
opt_tmax = 100;  % 初始温度
opt_tmin = 1.e-06;  % 终止温度
opt_decrate = 0.99;  % 下降速率
opt_its_a = 10 / grt_spd;  % 相位跳变量扰动强度
opt_its_phi = 0.2; % (rad)
opt_alpha = 0.7;  % 误差函数的正则参数
opt_K = 1000;  % 迭代次数

%% Intermediate Variables Init
temp = opt_tmax;  % 当前迭代温度
a = sort(rand(1, 2*grt_l));  % 相位突变点坐标
phi = pi; % 初始相位值
state = [a, phi];
t = disc_samp(a, 0, phi, grt_spd);  % 相位光栅后复透射率
p = diff_effi(t, grt_n);  % 各光强的衍射效率
[~,~,~, eval] = cost(p, opt_alpha, grt_dc);  % 代价
eval_all = zeros(1, 1000);  % 代价存储向量
count = 0;  % 计数器

%% Main
while(temp > opt_tmin)
    for i = 1:opt_K
        last_eval = eval;
        last_state = state;
        % 扰动整个状态 [a, phi]
        state = rand_dist(state, opt_its_a, opt_its_phi);
        % 拆分
        a_new = state(1:end-1);
        phi_new = state(end);
        % 重新计算
        t = disc_samp(a_new, 0, phi_new, grt_spd);
        p = diff_effi(t, grt_n);
        [eval1, eval2, eval3, eval] = cost(p, opt_alpha, grt_dc);
        if(eval < last_eval)
        elseif(exp(-(eval - last_eval) / temp) > 1 - 0.01 * rand())
        else
            state = last_state;
            eval = last_eval;
        end
    end
    temp = temp * opt_decrate;
    fprintf('均匀性误差:%f; 总效率惩罚:%f; 硬约束:%f; 总误差:%f\n',eval1,eval2,eval3,eval);
    if(count < 999)
        count = count + 1;
        eval_all(count) = eval;
    end
end

%% Display
a = state(1:end-1);
phi = state(end);
t = disc_samp(a, 0, phi, grt_spd);
x = linspace(0, 1, grt_spd);
figure;
plot(x, angle(t));
title("相位分布");

figure;
plot(eval_all);
title("代价");

t_disp = disc_samp(a, 0, phi, 50);
Nx = 50;
Ny = Nx*50;
t_1d_extended = repmat(t_disp, 1, Nx);
T_2d = repmat(t_1d_extended, Ny, 1);
F = fftshift(fft2(T_2d));      % 2D FFT + 零频居中
I = abs(F).^2;                 % 衍射强度（光强）
I = I ./ (sum(I(:)));
figure;
imshow(I, []);
title("频谱");

[Ny, Nx] = size(I);
center_row = floor(Ny / 2) + 1;   % MATLAB 索引从 1 开始
profile = I(center_row, :);       % 1 × Nx 向量
figure;
plot(profile);
title("频谱");


%% Discrete Sampling
% Input: 相位突变点坐标, (double) vector a; 刻蚀深度，(double) scalar phi(0~2pi);采样点个数, (int) scalar spd
% Output: 密集采样后点列的振幅透射率系数, (double) vector t
function [t] = disc_samp(a, phi0, phi1, spd)
t_phase = phi0 * ones(1, spd);  % initialize with background phase
L = length(a);
% Convert normalized positions to integer indices
idx = int32(a * spd);
idx(idx < 1) = 1;
idx(idx > spd) = spd;
% Fill the "on" regions: [a1,a2), [a3,a4), ..., [a_{2L-1}, a_{2L})
for k = 1:2:L
    start = idx(k);
    stop  = idx(k+1);
    t_phase(start:stop) = phi1;
end
t = exp(1j * t_phase);
end

%% Diffraction Efficiency Calculator
% Input: 密集采样后的振幅透射率系数, (double) vector t;
%        感兴趣的衍射级次, (int) scalar n
% Output: 各级光强的衍射效率, (double) vector p, 对应于0,1,...,grt_n
function [p_all] = diff_effi(t, n)
N = length(t);
T = fft(t);
P = abs(T).^2;
P = P / sum(P);  % normalize to total power = 1
% Positive and zero orders: m = 0, 1, ..., n
idx_pos = 1:min(n+1, N);
p_pos = P(idx_pos);
% Negative orders: m = -1, -2, ..., -n  --> FFT indices: N, N-1, ..., N-n+1
idx_neg = N : -1 : (N - n + 1);
idx_neg(idx_neg == 0) = N;  % MATLAB index from 1 to N
p_neg = P(idx_neg);
% Full target orders: [-n, ..., -1, 0, +1, ..., +n]
p_all = [flip(p_neg), p_pos];  % now length = 2n+1
end

%% Evaluation Function
% Input: 各级光强的衍射效率, (double) vector p; 正则参数, (double) scalar alpha;
%        预期总衍射效率, (double) scalar dc
% Output: 评价值, (double) scalar eval
function [eval1, eval2, eval3, eval] = cost(p, alpha, dc)
[~, col] = size(p);
pe = sum(p);
p_hat = pe / col;
eval1 = (1 - alpha) * (5 * sum((p - p_hat) .^ 2));
eval2 = alpha * (1 - pe) .^ 2;
eval3 = 5 * (sum(p > 1.1 * dc/col) + sum(p < 0.9 * dc/col)) * mean((p - dc/col).^2);
eval = eval1 + eval2 + eval3;
end

%% Random Disturbing
% Input: 相位突变点坐标, (double) vector a; 扰动强度, (double) scalar its
% Output: 扰动后的相位突变点坐标, (double) vector s
function [s] = rand_dist(state, its_a, its_phi)
a = state(1:end-1);
phi = state(end);
[~, col] = size(a);
a = (1 - 2 * rand(1,col)) .* its_a + a;
count = 1;
while(count < col)
    if(a(count + 1) < a(count))
        a(count + 1) = a(count);
    end
    count = count + 1;
end
a(a<0.) = 0.;
a(a>1.) = 1.;
a = sort(a);
phi = phi + (1 - 2 * rand()) * its_phi;
phi = mod(phi, 2*pi);  % 限制在 [0, 2π)
s = [a, phi];
end