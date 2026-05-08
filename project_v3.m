clear;
clc;
rng(1);
close all;

%% ================= 1. 시스템 파라미터 =================

state_name = {'Good','Normal','Bad'};
% 채널 상태 이름 정의

fading_loss = [1 4 8];
% 채널 상태별 SNR 감쇠량(dB)

target_list = [10 12 14];
% 목표 SNR 목록(dB)

A = 0:1:12;
% DQN이 선택 가능한 추가 전력 후보

numAction = length(A);
% action 개수

numstate = length(fading_loss);
% 채널 상태 개수

base_SNR = 12;
% 기본 SNR

P_channel = [
    0.80 0.15 0.05;
    0.20 0.60 0.20;
    0.05 0.25 0.70
];
% 채널 상태 전이 확률 행렬

P_target = [
    0.75 0.20 0.05;
    0.20 0.60 0.20;
    0.05 0.25 0.70
];
% 목표 SNR 전이 확률 행렬

%% ================= 2. DQN 환경 구성 =================

obsInfo = rlNumericSpec([3 1]);
% 상태 벡터 크기 정의
% [채널 상태, 목표 SNR, 이전 전력]

obsInfo.Name = "Channel Target PreviousPower";
% observation 이름 지정

actInfo = rlFiniteSetSpec(num2cell(A));
% action을 이산 집합으로 정의

actInfo.Name = "Additional Power";
% action 이름 지정

envParam.base_SNR = base_SNR;
% 환경 함수에서 사용할 기본 SNR 저장

envParam.fading_loss = fading_loss;
% 환경 함수에서 사용할 채널 감쇠량 저장

envParam.target_list = target_list;
% 환경 함수에서 사용할 목표 SNR 저장

envParam.P_channel = P_channel;
% 환경 함수에서 사용할 채널 전이 확률 저장

envParam.P_target = P_target;
% 환경 함수에서 사용할 목표 SNR 전이 확률 저장

envParam.numstate = numstate;
% 채널 상태 개수 저장

envParam.numTarget = length(target_list);
% 목표 SNR 개수 저장

envParam.maxPower = max(A);
% 최대 추가 전력 저장

envParam.stepsPerEpisode = 15;
% episode당 step 수 설정

env = rlFunctionEnv( ...
    obsInfo, ...
    actInfo, ...
    @(Action,Info) stepFcn(Action,Info,envParam), ...
    @() resetFcn(envParam));
% 사용자 정의 강화학습 환경 생성

%% ================= 3. DQN 신경망 구성 =================

net = [
    featureInputLayer(3, "Name", "state")
    % 입력층

    fullyConnectedLayer(24, "Name", "fc1")
    % 첫 번째 완전연결층

    reluLayer("Name", "relu1")
    % ReLU 활성화 함수

    fullyConnectedLayer(24, "Name", "fc2")
    % 두 번째 완전연결층

    reluLayer("Name", "relu2")
    % ReLU 활성화 함수

    fullyConnectedLayer(numAction, "Name", "qOutput")
    % action 개수만큼 Q-value 출력
];

critic = rlVectorQValueFunction(net, obsInfo, actInfo);
% 신경망을 Q-value 함수로 변환

%% ================= 4. DQN Agent 설정 =================

agentOpts = rlDQNAgentOptions;
% DQN agent 옵션 생성

agentOpts.DiscountFactor = 0.85;
% 미래 보상 할인율

agentOpts.UseDoubleDQN = true;
% Double DQN 사용

agentOpts.TargetUpdateFrequency = 20;
% target network 업데이트 주기

agentOpts.ExperienceBufferLength = 5000;
% replay buffer 크기

agentOpts.MiniBatchSize = 32;
% mini-batch 크기

agentOpts.EpsilonGreedyExploration.Epsilon = 0.3;
% 초기 탐험 확률

agentOpts.EpsilonGreedyExploration.EpsilonMin = 0.01;
% 최소 탐험 확률

agentOpts.EpsilonGreedyExploration.EpsilonDecay = 0.01;
% 탐험 확률 감소 속도

agentOpts.CriticOptimizerOptions.LearnRate = 0.001;
% 학습률

agentOpts.CriticOptimizerOptions.GradientThreshold = 1;
% gradient clipping 기준

agent = rlDQNAgent(critic, agentOpts);
% DQN agent 생성

%% ================= 5. 강화학습 학습 =================

trainOpts = rlTrainingOptions;
% 학습 옵션 생성

trainOpts.MaxEpisodes = 500;
% 최대 episode 수

trainOpts.MaxStepsPerEpisode = envParam.stepsPerEpisode;
% episode당 최대 step 수

trainOpts.ScoreAveragingWindowLength = 30;
% 평균 reward 계산 구간

trainOpts.Verbose = false;
% command window 출력 최소화

trainOpts.Plots = "training-progress";
% 학습 진행 창 표시

trainingStats = train(agent, env, trainOpts);
% DQN 학습 실행

%% ================= 6. 정책 확인 =================

disp('DQN 정책 확인');
% 정책 확인 문구 출력

disp('채널 / 목표SNR / 이전전력 별 선택 전력');
% 출력 항목 설명

test_prev_power = [0 4 8];
% 테스트용 이전 전력 값

for s = 1:numstate
    % 채널 상태 반복

    for t = 1:length(target_list)
        % 목표 SNR 반복

        for p = 1:length(test_prev_power)
            % 이전 전력 조건 반복

            obs = makeObservation(s, t, test_prev_power(p), envParam);
            % 현재 조건을 observation으로 변환

            act = getAction(agent, {obs});
            % 학습된 agent로 action 선택

            if iscell(act)
                act = act{1};
            end
            % action이 cell이면 숫자만 추출

            fprintf('%s, Target %d dB, Prev %d dB -> +%d dB\n', ...
                state_name{s}, target_list(t), test_prev_power(p), act);
            % 선택 전력 출력
        end
    end
end

%% ================= 7. BER 평가 =================

M = 4;
% 변조 차수

bitsPerSymbol = log2(M);
% 심볼당 비트 수

numSymbols = 2048;
% 한 번에 전송할 심볼 수

data_size = numSymbols * bitsPerSymbol;
% 전체 비트 수

SNR_eval = 0:2:30;
% 평가용 SNR 범위

iteration = 1000;
% BER 반복 횟수

prev_power_list = [0 4 8];
% BER 평가용 이전 전력 조건

ber_noRL = zeros(numstate, length(SNR_eval), length(target_list));
% No RL BER 저장 배열

ber_DQN = zeros(numstate, length(SNR_eval), length(target_list));
% DQN BER 저장 배열

for t = 1:length(target_list)
    % 목표 SNR 반복

    for s = 1:numstate
        % 채널 상태 반복

        for i = 1:length(SNR_eval)
            % 평가 SNR 반복

            error_noRL = 0;
            % No RL 오류 개수 초기화

            error_DQN_total = 0;
            % DQN 오류 개수 초기화

            current_SNR_noRL = SNR_eval(i) - fading_loss(s);
            % No RL 유효 SNR 계산

            for j = 1:iteration
                % No RL BER 반복 계산

                data_bit = randi([0 1], data_size, 1);
                % 랜덤 비트 생성

                data_mod = qammod(data_bit, M, ...
                    'InputType','bit', ...
                    'UnitAveragePower', true);
                % QPSK 변조

                rx_noise_noRL = awgn(data_mod, current_SNR_noRL, 'measured');
                % AWGN 잡음 추가

                rx_demod_noRL = qamdemod(rx_noise_noRL, M, ...
                    'OutputType','bit', ...
                    'UnitAveragePower', true);
                % QPSK 복조

                error_noRL = error_noRL + sum(data_bit ~= rx_demod_noRL);
                % bit error 누적
            end

            for p = 1:length(prev_power_list)
                % 이전 전력 조건 반복

                prev_power = prev_power_list(p);
                % 현재 이전 전력 설정

                obs = makeObservation(s, t, prev_power, envParam);
                % observation 생성

                act = getAction(agent, {obs});
                % DQN action 선택

                if iscell(act)
                    act = act{1};
                end
                % action이 cell이면 숫자만 추출

                current_SNR_DQN = SNR_eval(i) - fading_loss(s) + act;
                % DQN 적용 후 유효 SNR 계산

                for j = 1:iteration
                    % DQN BER 반복 계산

                    data_bit = randi([0 1], data_size, 1);
                    % 랜덤 비트 생성

                    data_mod = qammod(data_bit, M, ...
                        'InputType','bit', ...
                        'UnitAveragePower', true);
                    % QPSK 변조

                    rx_noise_DQN = awgn(data_mod, current_SNR_DQN, 'measured');
                    % DQN 조건에서 AWGN 잡음 추가

                    rx_demod_DQN = qamdemod(rx_noise_DQN, M, ...
                        'OutputType','bit', ...
                        'UnitAveragePower', true);
                    % QPSK 복조

                    error_DQN_total = error_DQN_total + sum(data_bit ~= rx_demod_DQN);
                    % DQN bit error 누적
                end
            end

            ber_noRL(s,i,t) = error_noRL / (data_size * iteration);
            % No RL BER 계산

            ber_DQN(s,i,t) = error_DQN_total / ...
                (data_size * iteration * length(prev_power_list));
            % DQN BER 계산
        end
    end
end

min_BER = 1 / (data_size * iteration);
% BER이 0일 때 semilogy 표시를 위한 최소 BER

ber_noRL(ber_noRL == 0) = min_BER;
% No RL BER 0값 보정

ber_DQN(ber_DQN == 0) = min_BER;
% DQN BER 0값 보정

%% ================= 8. Target SNR별 BER 그래프 =================

for t = 1:length(target_list)
    % 목표 SNR별 그래프 생성

    figure(t);
    % figure 생성

    semilogy(SNR_eval, ber_noRL(1,:,t), '--o');
    % No RL - Good 채널 BER

    hold on;
    % 같은 figure에 그래프 추가

    semilogy(SNR_eval, ber_noRL(2,:,t), '--s');
    % No RL - Normal 채널 BER

    semilogy(SNR_eval, ber_noRL(3,:,t), '--^');
    % No RL - Bad 채널 BER

    semilogy(SNR_eval, ber_DQN(1,:,t), '-o', 'LineWidth', 2);
    % DQN - Good 채널 BER

    semilogy(SNR_eval, ber_DQN(2,:,t), '-s', 'LineWidth', 2);
    % DQN - Normal 채널 BER

    semilogy(SNR_eval, ber_DQN(3,:,t), '-^', 'LineWidth', 2);
    % DQN - Bad 채널 BER

    grid on;
    % 격자 표시

    xlabel('SNR (dB)');
    % x축 이름

    ylabel('BER');
    % y축 이름

    title(['BER vs SNR, Target SNR = ', num2str(target_list(t)), ' dB']);
    % 그래프 제목

    legend( ...
        "No RL - Good", ...
        "No RL - Normal", ...
        "No RL - Bad", ...
        "DQN - Good", ...
        "DQN - Normal", ...
        "DQN - Bad");
    % 범례 표시

    xlim([0 30]);
    % x축 범위

    ylim([1e-6 1]);
    % y축 범위
end

%% ================= 9. 선택 전력 변화 테스트 =================

T = 50;
% 테스트 시간 step 수

state_history = zeros(1,T);
% 채널 상태 기록 배열

target_history = zeros(1,T);
% 목표 SNR 기록 배열

power_history = zeros(1,T);
% 선택 전력 기록 배열

delta_power = zeros(1,T);
% 전력 변화량 기록 배열

s = 1;
% 초기 채널 상태

target_index = 2;
% 초기 목표 SNR index

prev_power = 0;
% 초기 이전 전력

for k = 1:T
    % T step 동안 정책 테스트

    obs = makeObservation(s, target_index, prev_power, envParam);
    % 현재 상태 observation 생성

    act = getAction(agent, {obs});
    % DQN action 선택

    if iscell(act)
        act = act{1};
    end
    % action이 cell이면 숫자만 추출

    power_history(k) = act;
    % 선택 전력 저장

    delta_power(k) = abs(act - prev_power);
    % 이전 전력과 현재 전력 차이 저장

    state_history(k) = s;
    % 현재 채널 상태 저장

    target_history(k) = target_list(target_index);
    % 현재 목표 SNR 저장

    prev_power = act;
    % 현재 전력을 다음 step의 이전 전력으로 갱신

    r = rand;
    % 채널 전이용 난수 생성

    prob = cumsum(P_channel(s,:));
    % 채널 전이 누적 확률 계산

    s = find(r <= prob, 1);
    % 다음 채널 상태 결정

    r2 = rand;
    % 목표 SNR 전이용 난수 생성

    prob2 = cumsum(P_target(target_index,:));
    % 목표 SNR 전이 누적 확률 계산

    target_index = find(r2 <= prob2, 1);
    % 다음 목표 SNR 결정
end

%% ================= 10. 선택 전력 변화 그래프 =================

figure(4);
% 선택 전력 변화 그래프 figure 생성

plot(1:T, power_history, '-o', 'LineWidth', 2);
% 시간에 따른 선택 전력 그래프

grid on;
% 격자 표시

xlabel('Time Step');
% x축 이름

ylabel('Selected Additional Power (dB)');
% y축 이름

title('DQN Selected Power over Time');
% 그래프 제목

ylim([0 12]);
% y축 범위

%% ================= 로컬 함수 =================

function [InitialObservation,Info] = resetFcn(envParam)
% episode 시작 시 초기 상태를 생성하는 함수

    s = randi(envParam.numstate);
    % 초기 채널 상태를 무작위 선택

    target_index = randi(envParam.numTarget);
    % 초기 목표 SNR을 무작위 선택

    prev_power = 0;
    % episode 시작 시 이전 전력은 0으로 설정

    InitialObservation = makeObservation(s, target_index, prev_power, envParam);
    % 초기 observation 생성

    Info.State = s;
    % 현재 채널 상태 저장

    Info.TargetIndex = target_index;
    % 현재 목표 SNR index 저장

    Info.PrevPower = prev_power;
    % 이전 전력 저장

    Info.StepCount = 0;
    % step count 초기화

end

function [NextObservation,Reward,IsDone,UpdatedInfo] = stepFcn(Action,Info,envParam)
% action 입력 후 reward, 다음 상태, 종료 여부를 계산하는 함수

    s = Info.State;
    % 현재 채널 상태 불러오기

    target_index = Info.TargetIndex;
    % 현재 목표 SNR index 불러오기

    prev_power = Info.PrevPower;
    % 이전 전력 불러오기

    if iscell(Action)
        add_dB = Action{1};
    else
        add_dB = Action;
    end
    % action 값 추출

    target = envParam.target_list(target_index);
    % 현재 목표 SNR 값 선택

    snr_cur = envParam.base_SNR - envParam.fading_loss(s) + add_dB;
    % 현재 유효 SNR 계산

    if snr_cur >= target
        % 목표 SNR을 만족한 경우

        Reward = 20;
        % 기본 성공 보상

        if (snr_cur - target) <= 2
            Reward = Reward + 8;
        end
        % 목표 SNR을 2 dB 이내로 만족하면 추가 보상

        Reward = Reward - 1.5 * add_dB;
        % 추가 전력 사용량 패널티

    else
        % 목표 SNR 미달성 경우

        Reward = -40 - 10 * (target - snr_cur);
        % 부족한 SNR만큼 큰 패널티 부여

    end

    Reward = Reward - 0.5 * abs(add_dB - prev_power);
    % 전력 변화량 패널티

    r = rand;
    % 채널 전이 난수 생성

    prob = cumsum(envParam.P_channel(s,:));
    % 채널 전이 누적 확률 계산

    s_next = find(r <= prob, 1);
    % 다음 채널 상태 결정

    r2 = rand;
    % 목표 SNR 전이 난수 생성

    prob2 = cumsum(envParam.P_target(target_index,:));
    % 목표 SNR 전이 누적 확률 계산

    target_next = find(r2 <= prob2, 1);
    % 다음 목표 SNR index 결정

    Info.StepCount = Info.StepCount + 1;
    % step count 증가

    IsDone = Info.StepCount >= envParam.stepsPerEpisode;
    % episode 종료 여부 판단

    UpdatedInfo.State = s_next;
    % 다음 채널 상태 저장

    UpdatedInfo.TargetIndex = target_next;
    % 다음 목표 SNR 저장

    UpdatedInfo.PrevPower = add_dB;
    % 현재 action을 다음 step의 이전 전력으로 저장

    UpdatedInfo.StepCount = Info.StepCount;
    % 현재 step count 저장

    NextObservation = makeObservation(s_next, target_next, add_dB, envParam);
    % 다음 observation 생성

end

function obs = makeObservation(s, target_index, prev_power, envParam)
% DQN 입력용 observation 벡터를 만드는 함수

    channel_norm = (s - 1) / (envParam.numstate - 1);
    % 채널 상태 정규화
    % Good=0, Normal=0.5, Bad=1

    target_norm = (envParam.target_list(target_index) - min(envParam.target_list)) / ...
                  (max(envParam.target_list) - min(envParam.target_list));
    % 목표 SNR 정규화
    % 10 dB=0, 12 dB=0.5, 14 dB=1

    power_norm = prev_power / envParam.maxPower;
    % 이전 전력 정규화

    obs = [channel_norm; target_norm; power_norm];
    % 최종 observation 벡터 생성

end