clear;
clc;
rng(1);
close all;

%% ================= 1. 시스템 파라미터 =================

env_name = {'Urban','Rural'};
dist_name = {'Near','Middle','Far'};

state_name = {
    'Urban-Near'
    'Urban-Middle'
    'Urban-Far'
    'Rural-Near'
    'Rural-Middle'
    'Rural-Far'
};

distance_list = [200 300 500];

path_loss_exp_list = [3.2 2.2];

% Urban : ITU Vehicular A profile
urban_delay_sample = [0 1 3 4 7 10];
urban_power_dB = [0 -1 -9 -10 -15 -20];

% Rural : ITU Pedestrian B profile
rural_delay_sample = [0 1 3 5 8 15];
rural_power_dB = [0 -0.9 -4.9 -8 -7.8 -23.9];

urban_path_amp = 10.^(urban_power_dB/20);
rural_path_amp = 10.^(rural_power_dB/20);

urban_path_amp = urban_path_amp / norm(urban_path_amp);
rural_path_amp = rural_path_amp / norm(rural_path_amp);

d0 = 100;
PL0_dB = 0.5;

base_SNR = 30;
target_list = [20 25 30];

A = 0:1:30;
numAction = length(A);

numEnv = length(env_name);
numDist = length(distance_list);
numstate = numEnv * numDist;

FFT_Size = 256;
GI_Size = FFT_Size / 4;

P_channel = [
    0.80 0.15 0.05 0.00 0.00 0.00;
    0.20 0.60 0.20 0.00 0.00 0.00;
    0.05 0.25 0.70 0.00 0.00 0.00;
    0.00 0.00 0.00 0.80 0.15 0.05;
    0.00 0.00 0.00 0.20 0.60 0.20;
    0.00 0.00 0.00 0.05 0.25 0.70
];

P_target = [
    0.75 0.20 0.05;
    0.20 0.60 0.20;
    0.05 0.25 0.70
];

%% ================= 2. envParam 구성 =================

envParam.base_SNR = base_SNR;
envParam.env_name = env_name;
envParam.dist_name = dist_name;
envParam.distance_list = distance_list;
envParam.path_loss_exp_list = path_loss_exp_list;

envParam.urban_delay_sample = urban_delay_sample;
envParam.urban_path_amp = urban_path_amp;
envParam.rural_delay_sample = rural_delay_sample;
envParam.rural_path_amp = rural_path_amp;

envParam.d0 = d0;
envParam.PL0_dB = PL0_dB;
envParam.target_list = target_list;
envParam.P_channel = P_channel;
envParam.P_target = P_target;
envParam.numEnv = numEnv;
envParam.numDist = numDist;
envParam.numstate = numstate;
envParam.numTarget = length(target_list);
envParam.maxPower = max(A);
envParam.stepsPerEpisode = 20;
envParam.FFT_Size = FFT_Size;

gain_list = zeros(numstate,1);
path_power_list = zeros(numstate,1);
path_max_list = zeros(numstate,1);

for s = 1:numstate

    h = channelModel(s, envParam, false);
    H = fft(h, FFT_Size);

    gain_list(s) = mean(abs(H).^2);
    path_power_list(s) = sum(abs(h).^2);
    path_max_list(s) = max(abs(h));

end

envParam.maxChannelGain = max(gain_list);
envParam.maxPathPower = max(path_power_list);
envParam.maxPathAmp = max(path_max_list);

%% ================= 3. DQN 환경 구성 =================

obsInfo = rlNumericSpec([5 1]);
obsInfo.Name = "Channel Feature State";

actInfo = rlFiniteSetSpec(num2cell(A));
actInfo.Name = "Additional Power";

env = rlFunctionEnv( ...
    obsInfo, ...
    actInfo, ...
    @(Action,Info) stepFcn(Action,Info,envParam), ...
    @() resetFcn(envParam));

%% ================= 4. DQN 신경망 =================

net = [
    featureInputLayer(5,"Name","state")

    fullyConnectedLayer(64,"Name","fc1")
    reluLayer("Name","relu1")

    fullyConnectedLayer(64,"Name","fc2")
    reluLayer("Name","relu2")

    fullyConnectedLayer(numAction,"Name","qOutput")
];

critic = rlVectorQValueFunction(net, obsInfo, actInfo);

%% ================= 5. DQN Agent =================

agentOpts = rlDQNAgentOptions;

agentOpts.DiscountFactor = 0.85;
agentOpts.UseDoubleDQN = true;
agentOpts.TargetUpdateFrequency = 20;
agentOpts.ExperienceBufferLength = 10000;
agentOpts.MiniBatchSize = 64;

agentOpts.EpsilonGreedyExploration.Epsilon = 0.4;
agentOpts.EpsilonGreedyExploration.EpsilonMin = 0.01;
agentOpts.EpsilonGreedyExploration.EpsilonDecay = 0.005;

agentOpts.CriticOptimizerOptions.LearnRate = 0.001;
agentOpts.CriticOptimizerOptions.GradientThreshold = 1;

agent = rlDQNAgent(critic, agentOpts);

%% ================= 6. 채널 상태 확인 =================

disp('채널 상태별 이득 확인');

for s = 1:numstate

    h = channelModel(s, envParam, false);
    H = fft(h, FFT_Size);

    channel_gain_dB = 10*log10(mean(abs(H).^2));

    fprintf('%s: channel gain = %.2f dB, base effective SNR = %.2f dB\n', ...
        state_name{s}, channel_gain_dB, base_SNR + channel_gain_dB);

end

%% ================= 7. DQN 학습 =================

trainOpts = rlTrainingOptions;

trainOpts.MaxEpisodes = 500;
trainOpts.MaxStepsPerEpisode = envParam.stepsPerEpisode;
trainOpts.ScoreAveragingWindowLength = 50;
trainOpts.Verbose = false;
trainOpts.Plots = "training-progress";

trainingStats = train(agent, env, trainOpts);

%% ================= 8. 정책 확인 =================

disp('DQN 정책 확인');
disp('채널상태 / 목표SNR 별 선택 전력');

for s = 1:numstate

    for t = 1:length(target_list)

        h = channelModel(s, envParam, false);

        obs = makeObservation(h, t, envParam);

        act = getAction(agent, {obs});

        if iscell(act)
            act = act{1};
        end

        fprintf('%s, Target %d dB -> +%d dB\n', ...
            state_name{s}, target_list(t), act);

    end
end

%% ================= 9. BER 평가 =================

M = 4;
bitsPerSymbol = log2(M);

data_size = FFT_Size * bitsPerSymbol;

SNR_eval = 0:2:30;
iteration = 1000;

ber_noRL = zeros(numstate, length(SNR_eval), length(target_list));
ber_DQN = zeros(numstate, length(SNR_eval), length(target_list));

for t = 1:length(target_list)

    for s = 1:numstate

        h = channelModel(s, envParam, false);
        H = fft(h, FFT_Size).';

        obs = makeObservation(h, t, envParam);

        act = getAction(agent, {obs});

        if iscell(act)
            act = act{1};
        end

        for i = 1:length(SNR_eval)

            error_noRL = 0;
            error_DQN = 0;

            for j = 1:iteration

                data_bit = randi([0 1], data_size, 1);

                data_mod = qammod(data_bit, M, ...
                    'InputType','bit', ...
                    'UnitAveragePower', true);

                tx_time = sqrt(FFT_Size) * ifft(data_mod, FFT_Size);

                CP = tx_time(end-GI_Size+1:end);

                tx_cp = [CP; tx_time];

                %% ================= No RL =================

                rx_noise_noRL = applyChannelNoise(tx_cp, h, SNR_eval(i));

                rx_remove_cp_noRL = ...
                    rx_noise_noRL(GI_Size+1 : GI_Size+FFT_Size);

                rx_freq_noRL = ...
                    (1/sqrt(FFT_Size)) * fft(rx_remove_cp_noRL, FFT_Size);

                eq_data_noRL = rx_freq_noRL ./ H;

                rx_bit_noRL = qamdemod(eq_data_noRL, M, ...
                    'OutputType','bit', ...
                    'UnitAveragePower', true);

                error_noRL = ...
                    error_noRL + sum(data_bit ~= rx_bit_noRL);

                %% ================= DQN =================

                rx_noise_DQN = ...
                    applyChannelNoise(tx_cp, h, SNR_eval(i) + act);

                rx_remove_cp_DQN = ...
                    rx_noise_DQN(GI_Size+1 : GI_Size+FFT_Size);

                rx_freq_DQN = ...
                    (1/sqrt(FFT_Size)) * fft(rx_remove_cp_DQN, FFT_Size);

                eq_data_DQN = rx_freq_DQN ./ H;

                rx_bit_DQN = qamdemod(eq_data_DQN, M, ...
                    'OutputType','bit', ...
                    'UnitAveragePower', true);

                error_DQN = ...
                    error_DQN + sum(data_bit ~= rx_bit_DQN);

            end

            ber_noRL(s,i,t) = ...
                error_noRL / (data_size * iteration);

            ber_DQN(s,i,t) = ...
                error_DQN / (data_size * iteration);

        end
    end
end

%% ===== 0 BER 제거 =====

ber_noRL(ber_noRL == 0) = NaN;
ber_DQN(ber_DQN == 0) = NaN;

%% ================= 10. BER 그래프 =================

for t = 1:length(target_list)

    %% ===== Urban =====

    figure;

    semilogy(SNR_eval, ber_noRL(1,:,t), '--o');
    hold on;

    semilogy(SNR_eval, ber_noRL(2,:,t), '--s');
    semilogy(SNR_eval, ber_noRL(3,:,t), '--^');

    semilogy(SNR_eval, ber_DQN(1,:,t), '-o', 'LineWidth',2);
    semilogy(SNR_eval, ber_DQN(2,:,t), '-s', 'LineWidth',2);
    semilogy(SNR_eval, ber_DQN(3,:,t), '-^', 'LineWidth',2);

    grid on;

    xlabel('SNR (dB)');
    ylabel('BER');

    title(['Urban BER vs SNR, Target SNR = ', ...
        num2str(target_list(t)), ' dB']);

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

    %% ===== Rural =====

    figure;

    semilogy(SNR_eval, ber_noRL(4,:,t), '--o');
    hold on;

    semilogy(SNR_eval, ber_noRL(5,:,t), '--s');
    semilogy(SNR_eval, ber_noRL(6,:,t), '--^');

    semilogy(SNR_eval, ber_DQN(4,:,t), '-o', 'LineWidth',2);
    semilogy(SNR_eval, ber_DQN(5,:,t), '-s', 'LineWidth',2);
    semilogy(SNR_eval, ber_DQN(6,:,t), '-^', 'LineWidth',2);

    grid on;

    xlabel('SNR (dB)');
    ylabel('BER');

    title(['Rural BER vs SNR, Target SNR = ', ...
        num2str(target_list(t)), ' dB']);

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

    h = channelModel(s, envParam, true);

    InitialObservation = makeObservation(h, target_index, envParam);

    Info.State = s;
    Info.TargetIndex = target_index;
    Info.Channel = h;
    Info.StepCount = 0;

end

function [NextObservation,Reward,IsDone,UpdatedInfo] = ...
    stepFcn(Action,Info,envParam)

    s = Info.State;
    target_index = Info.TargetIndex;
    h = Info.Channel;

    if iscell(Action)
        add_dB = Action{1};
    else
        add_dB = Action;
    end

    target = envParam.target_list(target_index);

    H = fft(h, envParam.FFT_Size);

    channel_gain_dB = 10*log10(mean(abs(H).^2));

    snr_cur = ...
        envParam.base_SNR + channel_gain_dB + add_dB;

    snr_margin = snr_cur - target;

    if snr_margin >= 0

        successReward = 30;

        powerPenalty = 3.0 * add_dB;

        overshootPenalty = 4.0 * snr_margin;

        Reward = ...
            successReward - powerPenalty - overshootPenalty;

    else

        failPenalty = 50;

        shortagePenalty = 10.0 * abs(snr_margin);

        Reward = ...
            -failPenalty - shortagePenalty;

    end

    r = rand;

    prob = cumsum(envParam.P_channel(s,:));

    s_next = find(r <= prob, 1);

    r2 = rand;

    prob2 = cumsum(envParam.P_target(target_index,:));

    target_next = find(r2 <= prob2, 1);

    h_next = channelModel(s_next, envParam, true);

    Info.StepCount = Info.StepCount + 1;

    IsDone = ...
        Info.StepCount >= envParam.stepsPerEpisode;

    UpdatedInfo.State = s_next;
    UpdatedInfo.TargetIndex = target_next;
    UpdatedInfo.Channel = h_next;
    UpdatedInfo.StepCount = Info.StepCount;

    NextObservation = ...
        makeObservation(h_next, target_next, envParam);

end

function obs = makeObservation(h, target_index, envParam)

    path_power = sum(abs(h).^2);

    path_power_norm = ...
        path_power / envParam.maxPathPower;

    path_max = max(abs(h));

    path_max_norm = ...
        path_max / envParam.maxPathAmp;

    path_index = 0:length(h)-1;

    power_each_path = abs(h).^2;

    delay_feature = ...
        sum(path_index .* power_each_path) ...
        / sum(power_each_path);

    delay_feature_norm = ...
        delay_feature / (length(h)-1);

    H = fft(h, envParam.FFT_Size);

    channel_gain = mean(abs(H).^2);

    channel_gain_norm = ...
        channel_gain / envParam.maxChannelGain;

    target_norm = ...
        (envParam.target_list(target_index) ...
        - min(envParam.target_list)) ...
        / ...
        (max(envParam.target_list) ...
        - min(envParam.target_list));

    obs = [
        path_power_norm;
        path_max_norm;
        delay_feature_norm;
        channel_gain_norm;
        target_norm
    ];

    obs = min(obs, 1);
    obs = max(obs, 0);

end

function h = channelModel(s, envParam, useRandom)

    env_index = ceil(s / envParam.numDist);

    dist_index = mod(s-1, envParam.numDist) + 1;

    d = envParam.distance_list(dist_index);

    path_loss_exp = ...
        envParam.path_loss_exp_list(env_index);

    PL_dB = ...
        envParam.PL0_dB + ...
        10 * path_loss_exp * log10(d / envParam.d0);

    path_gain = 10^(-PL_dB / 20);

    if env_index == 1

        delay_sample = envParam.urban_delay_sample;
        path_amp = envParam.urban_path_amp;

    else

        delay_sample = envParam.rural_delay_sample;
        path_amp = envParam.rural_path_amp;

    end

    numPath = length(path_amp);

    h_length = max(delay_sample) + 1;

    h = zeros(1, h_length);

    if useRandom

        fading = ...
            (randn(1,numPath) + 1j*randn(1,numPath)) / sqrt(2);

    else

        fading = ones(1,numPath);

    end

    for k = 1:numPath

        tap_index = delay_sample(k) + 1;

        h(tap_index) = ...
            path_gain * path_amp(k) * fading(k);

    end

end

function y = applyChannelNoise(x, h, SNR_dB)

    rx_ch = conv(x, h(:));

    N0 = 10^(-SNR_dB/10);

    noise = sqrt(N0/2) * ...
        (randn(size(rx_ch)) + 1j*randn(size(rx_ch)));

    y = rx_ch + noise;

end