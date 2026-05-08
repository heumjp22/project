clear;
clc;
rng(1);
close all;

%% ================= 1. 시스템 파라미터 =================

state_name = {'Near','Middle','Far'};

distance_list = [50 80 120];
base_multipath = [1.0 0.5];

path_loss_exp = 2.5;
d0 = 50;
PL0_dB = 0;
random_level = 0.01;

target_list = [10 12 14];

A = 0:1:12;
numAction = length(A);
numstate = length(distance_list);

base_SNR = 12;
FFT_Size = 256;
GI_Size = FFT_Size / 4;

P_channel = [
    0.80 0.15 0.05;
    0.20 0.60 0.20;
    0.05 0.25 0.70
];

P_target = [
    0.75 0.20 0.05;
    0.20 0.60 0.20;
    0.05 0.25 0.70
];

%% ================= 2. DQN 환경 구성 =================

obsInfo = rlNumericSpec([5 1]);
obsInfo.Name = "Distance Based Two Path Channel";

actInfo = rlFiniteSetSpec(num2cell(A));
actInfo.Name = "Additional Power";

envParam.base_SNR = base_SNR;
envParam.distance_list = distance_list;
envParam.base_multipath = base_multipath;
envParam.path_loss_exp = path_loss_exp;
envParam.d0 = d0;
envParam.PL0_dB = PL0_dB;
envParam.random_level = random_level;
envParam.target_list = target_list;
envParam.P_channel = P_channel;
envParam.P_target = P_target;
envParam.numstate = numstate;
envParam.numTarget = length(target_list);
envParam.maxPower = max(A);
envParam.stepsPerEpisode = 15;
envParam.FFT_Size = FFT_Size;

env = rlFunctionEnv( ...
    obsInfo, ...
    actInfo, ...
    @(Action,Info) stepFcn(Action,Info,envParam), ...
    @() resetFcn(envParam));

%% ================= 3. DQN 신경망 구성 =================

net = [
    featureInputLayer(5, "Name", "state")

    fullyConnectedLayer(32, "Name", "fc1")
    reluLayer("Name", "relu1")

    fullyConnectedLayer(32, "Name", "fc2")
    reluLayer("Name", "relu2")

    fullyConnectedLayer(numAction, "Name", "qOutput")
];

critic = rlVectorQValueFunction(net, obsInfo, actInfo);

%% ================= 4. DQN Agent 설정 =================

agentOpts = rlDQNAgentOptions;

agentOpts.DiscountFactor = 0.85;
agentOpts.UseDoubleDQN = true;
agentOpts.TargetUpdateFrequency = 20;
agentOpts.ExperienceBufferLength = 5000;
agentOpts.MiniBatchSize = 32;

agentOpts.EpsilonGreedyExploration.Epsilon = 0.3;
agentOpts.EpsilonGreedyExploration.EpsilonMin = 0.01;
agentOpts.EpsilonGreedyExploration.EpsilonDecay = 0.01;

agentOpts.CriticOptimizerOptions.LearnRate = 0.001;
agentOpts.CriticOptimizerOptions.GradientThreshold = 1;

agent = rlDQNAgent(critic, agentOpts);

%% ================= 5. 거리별 채널 이득 확인 =================

disp('거리별 채널 이득 확인');

for s = 1:numstate

    h = getChannel(s, envParam, false);
    H = fft(h, FFT_Size);
    channel_gain_dB = 10*log10(mean(abs(H).^2));

    fprintf('%s: channel gain = %.2f dB, base effective SNR = %.2f dB\n', ...
        state_name{s}, channel_gain_dB, base_SNR + channel_gain_dB);

end

%% ================= 6. 강화학습 학습 =================

trainOpts = rlTrainingOptions;

trainOpts.MaxEpisodes = 500;
trainOpts.MaxStepsPerEpisode = envParam.stepsPerEpisode;
trainOpts.ScoreAveragingWindowLength = 30;
trainOpts.Verbose = false;
trainOpts.Plots = "training-progress";

trainingStats = train(agent, env, trainOpts);

%% ================= 7. 정책 확인 =================

disp('DQN 정책 확인');
disp('거리 / 목표SNR / 이전전력 별 선택 전력');

test_prev_power = [0 4 8];

for s = 1:numstate

    for t = 1:length(target_list)

        for p = 1:length(test_prev_power)

            h = getChannel(s, envParam, false);

            obs = makeObservation(h, t, test_prev_power(p), envParam);

            act = getAction(agent, {obs});

            if iscell(act)
                act = act{1};
            end

            fprintf('%s, Target %d dB, Prev %d dB -> +%d dB\n', ...
                state_name{s}, target_list(t), test_prev_power(p), act);

        end
    end
end

%% ================= 8. 선택 전력 변화 테스트 =================

T = 50;

state_history = zeros(1,T);
target_history = zeros(1,T);
power_history = zeros(1,T);
snr_history = zeros(1,T);

s = 1;
target_index = 2;
prev_power = 0;

for k = 1:T

    h = getChannel(s, envParam, true);

    obs = makeObservation(h, target_index, prev_power, envParam);

    act = getAction(agent, {obs});

    if iscell(act)
        act = act{1};
    end

    H = fft(h, FFT_Size);
    channel_gain_dB = 10*log10(mean(abs(H).^2));
    snr_cur = base_SNR + channel_gain_dB + act;

    power_history(k) = act;
    snr_history(k) = snr_cur;

    state_history(k) = s;
    target_history(k) = target_list(target_index);

    prev_power = act;

    r = rand;
    prob = cumsum(P_channel(s,:));
    s = find(r <= prob, 1);

    r2 = rand;
    prob2 = cumsum(P_target(target_index,:));
    target_index = find(r2 <= prob2, 1);

end

%% ================= 9. 선택 전력 변화 그래프 =================

figure(1);

plot(1:T, power_history, '-o', 'LineWidth', 2);

grid on;
xlabel('Time Step');
ylabel('Selected Additional Power (dB)');
title('DQN Selected Power over Time');
ylim([0 12]);

%% ================= 10. 유효 SNR 변화 그래프 =================

figure(2);

plot(1:T, snr_history, '-o', 'LineWidth', 2);
hold on;
plot(1:T, target_history, '--', 'LineWidth', 2);

grid on;
xlabel('Time Step');
ylabel('SNR (dB)');
title('Effective SNR and Target SNR over Time');
legend('Effective SNR', 'Target SNR');

%% ================= 11. 거리 상태 변화 그래프 =================

figure(3);

stairs(1:T, state_history, '-o', 'LineWidth', 2);

grid on;
xlabel('Time Step');
ylabel('Distance State');
title('Distance State over Time');

yticks(1:3);
yticklabels(state_name);

%% ================= 12. BER 평가 =================

M = 4;
bitsPerSymbol = log2(M);

data_size = FFT_Size * bitsPerSymbol;

SNR_eval = 0:2:30;
iteration = 1000;

prev_power_BER = 0;

ber_noRL = zeros(numstate, length(SNR_eval), length(target_list));
ber_DQN = zeros(numstate, length(SNR_eval), length(target_list));

for t = 1:length(target_list)

    for s = 1:numstate

        h = getChannel(s, envParam, false);
        H = fft(h, FFT_Size).';

        obs = makeObservation(h, t, prev_power_BER, envParam);

        act = getAction(agent, {obs});

        if iscell(act)
            act = act{1};
        end

        fprintf('%s, Target %d dB BER 평가용 DQN Power = +%d dB\n', ...
            state_name{s}, target_list(t), act);

        for i = 1:length(SNR_eval)

            error_noRL = 0;
            error_DQN = 0;

            for j = 1:iteration

                %% ================= No RL =================

                data_bit = randi([0 1], data_size, 1);

                data_mod = qammod(data_bit, M, ...
                    'InputType','bit', ...
                    'UnitAveragePower', true);

                tx_time = sqrt(FFT_Size) * ifft(data_mod, FFT_Size);

                CP = tx_time(end-GI_Size+1:end);

                tx_cp = [CP; tx_time];

                rx_ch = multipathChannel(tx_cp, h);

                rx_noise = addComplexNoise(rx_ch, SNR_eval(i));

                rx_remove_cp = rx_noise(GI_Size+1 : GI_Size+FFT_Size);

                rx_freq = (1/sqrt(FFT_Size)) * fft(rx_remove_cp, FFT_Size);

                eq_data = rx_freq ./ H;

                rx_bit = qamdemod(eq_data, M, ...
                    'OutputType','bit', ...
                    'UnitAveragePower', true);

                error_noRL = error_noRL + sum(data_bit ~= rx_bit);

                %% ================= DQN =================

                data_bit = randi([0 1], data_size, 1);

                data_mod = qammod(data_bit, M, ...
                    'InputType','bit', ...
                    'UnitAveragePower', true);

                tx_time = sqrt(FFT_Size) * ifft(data_mod, FFT_Size);

                CP = tx_time(end-GI_Size+1:end);

                tx_cp = [CP; tx_time];

                rx_ch = multipathChannel(tx_cp, h);

                rx_noise = addComplexNoise(rx_ch, SNR_eval(i) + act);

                rx_remove_cp = rx_noise(GI_Size+1 : GI_Size+FFT_Size);

                rx_freq = (1/sqrt(FFT_Size)) * fft(rx_remove_cp, FFT_Size);

                eq_data = rx_freq ./ H;

                rx_bit = qamdemod(eq_data, M, ...
                    'OutputType','bit', ...
                    'UnitAveragePower', true);

                error_DQN = error_DQN + sum(data_bit ~= rx_bit);

            end

            ber_noRL(s,i,t) = error_noRL / (data_size * iteration);
            ber_DQN(s,i,t) = error_DQN / (data_size * iteration);

        end
    end
end

min_BER = 1 / (data_size * iteration);

ber_noRL(ber_noRL == 0) = min_BER;
ber_DQN(ber_DQN == 0) = min_BER;

%% ================= 13. Target SNR별 BER 그래프 =================

for t = 1:length(target_list)

    figure(3 + t);

    semilogy(SNR_eval, ber_noRL(1,:,t), '--o');
    hold on;
    semilogy(SNR_eval, ber_noRL(2,:,t), '--s');
    semilogy(SNR_eval, ber_noRL(3,:,t), '--^');

    semilogy(SNR_eval, ber_DQN(1,:,t), '-o', 'LineWidth', 2);
    semilogy(SNR_eval, ber_DQN(2,:,t), '-s', 'LineWidth', 2);
    semilogy(SNR_eval, ber_DQN(3,:,t), '-^', 'LineWidth', 2);

    grid on;

    xlabel('SNR (dB)');
    ylabel('BER');

    title(['BER vs SNR, Target SNR = ', num2str(target_list(t)), ' dB']);

    legend( ...
        "No RL - Near", ...
        "No RL - Middle", ...
        "No RL - Far", ...
        "DQN - Near", ...
        "DQN - Middle", ...
        "DQN - Far", ...
        'Location','southwest');

    xlim([0 30]);
    ylim([1e-6 1]);

end

%% ================= 로컬 함수 =================

function [InitialObservation,Info] = resetFcn(envParam)

    s = randi(envParam.numstate);
    target_index = randi(envParam.numTarget);
    prev_power = 0;

    h = getChannel(s, envParam, true);

    InitialObservation = makeObservation(h, target_index, prev_power, envParam);

    Info.State = s;
    Info.TargetIndex = target_index;
    Info.PrevPower = prev_power;
    Info.Channel = h;
    Info.StepCount = 0;

end

function [NextObservation,Reward,IsDone,UpdatedInfo] = stepFcn(Action,Info,envParam)

    s = Info.State;
    target_index = Info.TargetIndex;
    prev_power = Info.PrevPower;
    h = Info.Channel;

    if iscell(Action)
        add_dB = Action{1};
    else
        add_dB = Action;
    end

    target = envParam.target_list(target_index);

    H = fft(h, envParam.FFT_Size);
    channel_gain_dB = 10*log10(mean(abs(H).^2));

    snr_cur = envParam.base_SNR + channel_gain_dB + add_dB;

    if snr_cur >= target

        Reward = 20;

        if (snr_cur - target) <= 2
            Reward = Reward + 8;
        end

        Reward = Reward - 2.0 * add_dB;

    else

        Reward = -40 - 10 * (target - snr_cur);

    end

    Reward = Reward - 0.5 * abs(add_dB - prev_power);

    r = rand;
    prob = cumsum(envParam.P_channel(s,:));
    s_next = find(r <= prob, 1);

    r2 = rand;
    prob2 = cumsum(envParam.P_target(target_index,:));
    target_next = find(r2 <= prob2, 1);

    h_next = getChannel(s_next, envParam, true);

    Info.StepCount = Info.StepCount + 1;

    IsDone = Info.StepCount >= envParam.stepsPerEpisode;

    UpdatedInfo.State = s_next;
    UpdatedInfo.TargetIndex = target_next;
    UpdatedInfo.PrevPower = add_dB;
    UpdatedInfo.Channel = h_next;
    UpdatedInfo.StepCount = Info.StepCount;

    NextObservation = makeObservation(h_next, target_next, add_dB, envParam);

end

function obs = makeObservation(h, target_index, prev_power, envParam)

    h1_abs = abs(h(1));
    h2_abs = abs(h(2));

    H = fft(h, envParam.FFT_Size);
    channel_gain = mean(abs(H).^2);

    max_gain = getMaxChannelGain(envParam);
    channel_gain_norm = channel_gain / max_gain;

    target_norm = (envParam.target_list(target_index) - min(envParam.target_list)) / ...
                  (max(envParam.target_list) - min(envParam.target_list));

    power_norm = prev_power / envParam.maxPower;

    obs = [
        h1_abs;
        h2_abs;
        channel_gain_norm;
        target_norm;
        power_norm
    ];

end

function h = getChannel(s, envParam, useRandom)

    d = envParam.distance_list(s);

    PL_dB = envParam.PL0_dB + ...
            10 * envParam.path_loss_exp * log10(d / envParam.d0);

    path_gain = 10^(-PL_dB / 20);

    base_h = path_gain * envParam.base_multipath;

    if useRandom
        fading = 1 + envParam.random_level * ...
            (randn(1,2) + 1j*randn(1,2));
    else
        fading = [1 1];
    end

    h = base_h .* fading;

end

function y = multipathChannel(x, h)

    y = conv(x, h(:));

end

function y = addComplexNoise(x, SNR_dB)

    N0 = 10^(-SNR_dB/10);

    noise = sqrt(N0/2) * ...
        (randn(size(x)) + 1j*randn(size(x)));

    y = x + noise;

end

function max_gain = getMaxChannelGain(envParam)

    gain_list = zeros(envParam.numstate,1);

    for s = 1:envParam.numstate

        h = getChannel(s, envParam, false);

        H = fft(h, envParam.FFT_Size);

        gain_list(s) = mean(abs(H).^2);

    end

    max_gain = max(gain_list);

end