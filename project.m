clear;
clc;
%% ================= 1. 시스템 파라미터 =================
base_SNR = 12;                        % 채널 감쇠와 추가 전력을 고려하기 전 기준 SNR.
target = 12;                          % 목표 SNR

state_name = {'Good','Normal','Bad'}; % 채널 상태 이름 정의.
fading_loss = [1 4 8];                % 각 채널 상태별 감쇠량을 dB 단위로 설정.

A = 0:1:12;                           % 강화학습의 행동 공간 (추가 전력을 0 dB ~ 12 dB 까지 1dB 간격으로 선택 가능)
numstate = length(fading_loss);       % 상태 개수 (Good, Normal, Bad 3개)
numAction = numel(A);                 % 행동 개수 (0 dB ~ 12 dB 총 13개)

%% ================= 2. 상태 전이 확률 =================
P_channel = [
    0.80 0.15 0.05; % 현재 Good일때 다음 상태 확률 (Good,Nomal,Bad 순서)
    0.20 0.60 0.20; % 현재 Nomal일때 다음 상태 확률 (Good,Nomal,Bad 순서)
    0.05 0.25 0.70  % 현재 Bad일때 다음 상태 확률 (Good,Nomal,Bad 순서)
];

%% ================= 3. Q-learning 설정 =================
Q = zeros(numstate, numAction); % Q-table 생성 (3X13 행렬)
 
LR = 0.15; % Learning Rate: 새로운 학습 결과를 기존 Q값에 얼마나 반영할지 결정
DF = 0.85; % Discount Factor 미래 보상을 얼마나 중요하게 볼지 결정
Epsilon = 0.05; % 탐험 확률: 5%의 확률로 랜덤 행동을 선택하고, 95%의 확률로 현재 가장 좋은 행동을 선택함

numEpisodes = 50000; % 학습 에피소드 수
stepsPerEpisode = 20; % 한 에피소드 안에서 20번 상태 이동과 행동 선택을 반복

%% ================= 4. Q-learning 학습 =================
for ep = 1:numEpisodes % 50,000번 학습 반복 시작

    s = randi(numstate); % 초기 채널 상태를 랜덤하게 선택 (s=1:Good, s=2:Normal, s=3:Bad)

    for step = 1:stepsPerEpisode % 각 에피소드 안에서 20번 행동을 선택하고 상태를 전이함

        % ε-greedy
        if rand < Epsilon % 0 ~ 1 사이 난수를 만들고 그값이 0.05보다 작으면 탐험 수행
            k = randi(numAction); % 랜덤하게 행동 하나 선택(0 ~ 12dB)
        else % 탐험이 아니라면 현재까지 학습한 Q값을 이용.
            [~, k] = max(Q(s,:)); % 현재상태 s에서 Q값이 가장 큰 행동을 선택 (최대값 자체는 버리고 k값만 사용)
        end % 행동 조건문 종료

        add_dB = A(k); % 선택된 행동 번호 k를 실제 추가 전력 값으로 변환

        % 현재 SNR 계산
        snr_cur = base_SNR - fading_loss(s) + add_dB;

        % 보상 함수
        if snr_cur >= target % 현재 SNR이 목표 SNR 이상인지 확인
            reward = 30 - 3 * add_dB - 5 * abs(snr_cur - target); % 목표 SNR을 만족하면 기본 보상 30, 추가 전력을 많이 쓰면 감점,목표 SNR에서 크게 벗어나면 감점
        else % 목표 SNR을 만족하지 못한 경우.                                                    
            reward = -30 - 5 * (target - snr_cur); % 페널티를 부여, 목표보다 부족할수록 더 큰 페널티
        end

        % 상태 전이
        r = rand; % 0 ~ 1사이의 난수 생성
        prob = cumsum(P_channel(s,:)); % 현재상태 s의 전이 확률을 누적합으로 변환
        s_next = find(r <= prob, 1); % 난수 r이 누적 확률의 어느 구간에 들어가는지 보고 다음 상태 선택.

        % Q 업데이트
        Q_target = reward + DF * max(Q(s_next,:)); % Q-learning 목표값 계산 (현재 보상 + 미래에 얻을수 있는 최대 보상)
        Q(s,k) = Q(s,k) + LR * (Q_target - Q(s,k)); % Q-table 업데이트 (기존 Q값을 목표값 쪽으로 조금 이동시킴)
        s = s_next; % 다음 step에서는 현재 상태를 s_next로 바꿔서 진행
    end
end

%% ================= 5. 학습 결과 =================
[~, index] = max(Q, [], 2); % 각 상태별로 Q값이 가장 큰 행동의 인덱스를 찾음.
Action = A(index); % 행동 인덱스를 실제 추가 전력 dB 값으로 변환

disp('상태별 최적 추가 전력');
for s = 1:numstate
    fprintf('%s 채널: +%d dB\n', state_name{s}, Action(s)); % 상태 이름과 학습된 추가 전력 출력
end

%% ================= 6. BER 비교 =================
M = 4; % 변조 차수 설정(QPSK)
bitsPerSymbol = log2(M); % 심볼당 비트 수 계산

numSymbols = 2048; % 한 번에 사용할 심볼 수
SNR_eval = 0:2:30; % BER을 측정할 SNR 범위    

data_size = numSymbols * bitsPerSymbol; % 전송 비트 수 계산
iteration = 1000; % 각 SNR마다 1000번 반복 시뮬레이션

ber_noRL = zeros(numstate, numel(SNR_eval)); % BER 결과 저장 배열 생성
ber_RL   = zeros(numstate, numel(SNR_eval)); % BER 결과 저장 배열 생성

for s = 1:numstate % Good, Normal, Bad 상태별로 BER 계산

    for i = 1:numel(SNR_eval) % 각 SNR 값마다 BER 계산
 
        error_noRL = 0; % 에러 비트 수 초기화
        error_RL = 0; % 에러 비트 수 초기화

        current_SNR_noRL = SNR_eval(i); % 강화학습 적용 전 SNR
        current_SNR_RL   = SNR_eval(i) + Action(s); % 강화학습 적용 후 SNR (학습된 추가 전력만큼 SNR이 증가함)

       for j = 1:iteration % 같은 SNR에서 1000번 랜덤 데이터를 생성하여 평균 BER 계산

            %% 데이터 생성
            data_bit = randi([0 1], data_size, 1); % 랜덤 비트 생성

            %% QPSK 변조 
            data_mod = qammod(data_bit, M, ...
                'InputType','bit', ...
                'UnitAveragePower', true); % MATLAB 기본 함수 qammod를 사용해서 QPSK 변조 수행

            %% ===== 강화학습 미적용 =====
            [rx_noRL, h_noRL] = simple_fading_channel(data_mod, s); % 사용자 정의 fading 채널 통과 (rx_noRL: 채널을 지난 수신 신호, h_noRL: 채널 계수)

            rx_noise_noRL = awgn(rx_noRL, current_SNR_noRL, 0); % AWGN 잡음 추가 (MATLAB 기본 함수 awgn 사용)

            rx_eq_noRL = rx_noise_noRL / h_noRL; % 채널 보상

            rx_demod_noRL = qamdemod(rx_eq_noRL, M, ...
                'OutputType','bit', ...
                'UnitAveragePower', true); % QPSK 복조

            error_noRL = error_noRL + sum(data_bit ~= rx_demod_noRL); % 비트 에러 수 계산

            %% ===== 강화학습 적용 =====
            [rx_RL, h_RL] = simple_fading_channel(data_mod, s); % 사용자 정의 fading 채널 통과

            rx_noise_RL = awgn(rx_RL, current_SNR_RL, 0); % AWGN 잡음 추가 (MATLAB 기본 함수 awgn 사용)
            
            rx_eq_RL = rx_noise_RL / h_RL; % 채널 보상

            rx_demod_RL = qamdemod(rx_eq_RL, M, ...
                'OutputType','bit', ...
                'UnitAveragePower', true); % QPSK 복조

            error_RL = error_RL + sum(data_bit ~= rx_demod_RL); % 비트 에러 수 계산

        end

        ber_noRL(s,i) = error_noRL / (data_size * iteration); % 강화학습 적용 전 BER 계산 (BER = 에러 비트 수 / 전체 전송 비트 수)
        ber_RL(s,i)   = error_RL / (data_size * iteration); % 강화학습 적용 후 BER 계산 (BER = 에러 비트 수 / 전체 전송 비트 수)

    end
end

%% ===== BER 0 보정 =====
min_BER = 1 / (data_size * iteration); % 시뮬레이션에서 관측 가능한 최소 BER 계산

ber_noRL(ber_noRL == 0) = min_BER;
ber_RL(ber_RL == 0) = min_BER;

%% ================= 7. 그래프 =================
figure('Position', [100, 100, 900, 650]);

semilogy(SNR_eval, ber_noRL(1,:), '--o'); % Good 채널의 강화학습 적용 전 BER 그래프
hold on;

semilogy(SNR_eval, ber_noRL(2,:), '--s'); % Normal 채널의 강화학습 적용 전 BER 그래프
semilogy(SNR_eval, ber_noRL(3,:), '--^'); % Bad 채널의 강화학습 적용 전 BER 그래프

semilogy(SNR_eval, ber_RL(1,:), '-o', 'LineWidth', 2); % Good 채널의 강화학습 적용 후 BER 그래프
semilogy(SNR_eval, ber_RL(2,:), '-s', 'LineWidth', 2); % Normal 채널의 강화학습 적용 후 BER 그래프
semilogy(SNR_eval, ber_RL(3,:), '-^', 'LineWidth', 2); % Bad 채널의 강화학습 적용 후 BER 그래프

grid on;

xlabel('SNR (dB)');
ylabel('BER');
title('BER vs SNR (강화학습 전 vs 강화학습 후)');

legend( ...
    "강화학습 적용전 - Good", ...
    "강화학습 적용전 - Normal", ...
    "강화학습 적용전 - Bad", ...
    "강화학습 적용후 - Good (+" + num2str(Action(1)) + " dB)", ...
    "강화학습 적용후 - Normal (+" + num2str(Action(2)) + " dB)", ...
    "강화학습 적용후 - Bad (+" + num2str(Action(3)) + " dB)", ...
    'Location','southwest');

xlim([0 30]); % x축 범위를 0~30 dB로 제한
ylim([1e-6 1]); % y축 BER 범위를 10^-6부터 1까지 표시