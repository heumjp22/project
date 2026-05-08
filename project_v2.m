clear;
clc;
rng(1);
close all;

%% ================= 1. 시스템 파라미터 =================
base_SNR = 12;
target = 12;

state_name = {'Good','Normal','Bad'};
fading_loss = [1 4 8];

A = 0:1:12;
numstate = length(fading_loss);

P_channel = [
    0.80 0.15 0.05;
    0.20 0.60 0.20;
    0.05 0.25 0.70
];

%% ================= 2. RL 환경 구성 =================
obsInfo = rlFiniteSetSpec(1:numstate);
obsInfo.Name = "Channel State";

actInfo = rlFiniteSetSpec(A);
actInfo.Name = "Additional Power";

envParam.base_SNR = base_SNR;
envParam.target = target;
envParam.fading_loss = fading_loss;
envParam.P_channel = P_channel;
envParam.numstate = numstate;
envParam.stepsPerEpisode = 20;

env = rlFunctionEnv( ...
    obsInfo, ...
    actInfo, ...
    @(Action,Info) stepFcn(Action,Info,envParam), ...
    @() resetFcn(envParam));

%% ================= 3. Q-learning Agent =================
qTable = rlTable(obsInfo, actInfo);
qFunc = rlQValueFunction(qTable, obsInfo, actInfo);

agentOpts = rlQAgentOptions;
agentOpts.DiscountFactor = 0.85;
agentOpts.EpsilonGreedyExploration.Epsilon = 0.05;
agentOpts.CriticOptimizerOptions.LearnRate = 0.15;

agent = rlQAgent(qFunc, agentOpts);

%% ================= 4. 강화학습 학습 =================
trainOpts = rlTrainingOptions;
trainOpts.MaxEpisodes = 500;
trainOpts.MaxStepsPerEpisode = envParam.stepsPerEpisode;
trainOpts.ScoreAveragingWindowLength = 50;
trainOpts.Verbose = false;
trainOpts.Plots = "training-progress";

trainingStats = train(agent, env, trainOpts);

%% ================= 5. 학습 결과 =================
Action = zeros(1,numstate);

for s = 1:numstate
    act = getAction(agent,{s});
    if iscell(act)
        act = act{1};
    end
    Action(s) = act;
end

disp('상태별 최적 추가 전력');
for s = 1:numstate
    fprintf('%s 채널: +%d dB\n', state_name{s}, Action(s));
end

%% ================= 6. BER 비교 =================
M = 4;
bitsPerSymbol = log2(M);

numSymbols = 2048;
SNR_eval = 0:2:30;

data_size = numSymbols * bitsPerSymbol;
iteration = 5000;

ber_noRL = zeros(numstate, numel(SNR_eval));
ber_RL   = zeros(numstate, numel(SNR_eval));

for s = 1:numstate
    for i = 1:numel(SNR_eval)

        error_noRL = 0;
        error_RL = 0;

        current_SNR_noRL = SNR_eval(i) - fading_loss(s);
        current_SNR_RL   = SNR_eval(i) - fading_loss(s) + Action(s);

        for j = 1:iteration

            %% 데이터 생성
            data_bit = randi([0 1], data_size, 1);

            %% QPSK 변조
            data_mod = qammod(data_bit, M, ...
                'InputType','bit', ...
                'UnitAveragePower', true);

            %% ===== RL 미적용 =====
            rx_noise_noRL = awgn(data_mod, current_SNR_noRL, 'measured');

            rx_demod_noRL = qamdemod(rx_noise_noRL, M, ...
                'OutputType','bit', ...
                'UnitAveragePower', true);

            error_noRL = error_noRL + sum(data_bit ~= rx_demod_noRL);

            %% ===== RL 적용 =====
            rx_noise_RL = awgn(data_mod, current_SNR_RL, 'measured');

            rx_demod_RL = qamdemod(rx_noise_RL, M, ...
                'OutputType','bit', ...
                'UnitAveragePower', true);

            error_RL = error_RL + sum(data_bit ~= rx_demod_RL);

        end

        ber_noRL(s,i) = error_noRL / (data_size * iteration);
        ber_RL(s,i)   = error_RL / (data_size * iteration);

    end
end

%% ================= 7. BER 보정 =================
min_BER = 1 / (data_size * iteration);

ber_noRL(ber_noRL == 0) = min_BER;
ber_RL(ber_RL == 0) = min_BER;

%% ================= 8. 그래프 =================
figure;

semilogy(SNR_eval, ber_noRL(1,:), '--o'); hold on;
semilogy(SNR_eval, ber_noRL(2,:), '--s');
semilogy(SNR_eval, ber_noRL(3,:), '--^');

semilogy(SNR_eval, ber_RL(1,:), '-o', 'LineWidth',2);
semilogy(SNR_eval, ber_RL(2,:), '-s', 'LineWidth',2);
semilogy(SNR_eval, ber_RL(3,:), '-^', 'LineWidth',2);

grid on;
xlabel('SNR (dB)');
ylabel('BER');
title('BER vs SNR (RL 전력 제어)');

legend( ...
    "강화학습 전 - Good", ...
    "강화학습 전 - Normal", ...
    "강화학습 전 - Bad", ...
    "강화학습 후 - Good", ...
    "강화학습 후 - Normal", ...
    "강화학습 후 - Bad");

xlim([0 30]);
ylim([1e-6 1]);

%% ================= 로컬 함수 =================

function [InitialObservation,Info] = resetFcn(envParam)

    s = randi(envParam.numstate);

    InitialObservation = s;
    Info.State = s;
    Info.StepCount = 0;

end

function [NextObservation,Reward,IsDone,UpdatedInfo] = stepFcn(Action,Info,envParam)

    s = Info.State;
    add_dB = Action;

    snr_cur = envParam.base_SNR - envParam.fading_loss(s) + add_dB;

    %% ===== 보상함수 =====
    if snr_cur >= envParam.target

        Reward = 20;

        if (snr_cur - envParam.target) <= 2
            Reward = Reward + 5;
        end

        if s == 1
            if add_dB <= 2
                Reward = Reward + 10;
            end

        elseif s == 2
            if add_dB <= 5
                Reward = Reward + 7;
            end

        elseif s == 3
            if add_dB <= 9
                Reward = Reward + 5;
            end
        end

    else

        Reward = -30 - 10*(envParam.target - snr_cur);

    end

    Reward = Reward - 1.5 * add_dB;

    %% ===== 다음 채널 상태 결정 =====
    r = rand;
    prob = cumsum(envParam.P_channel(s,:));
    s_next = find(r <= prob,1);

    Info.StepCount = Info.StepCount + 1;
    IsDone = Info.StepCount >= envParam.stepsPerEpisode;

    UpdatedInfo.State = s_next;
    UpdatedInfo.StepCount = Info.StepCount;

    NextObservation = s_next;

end