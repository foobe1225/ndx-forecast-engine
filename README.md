# NDX Forecast Engine v0.2 Web

개인용 금융 연구 프로그램. 일봉·주봉·월봉 OHLC, SMA Ribbon, 과거 유사 구간, 미래 캔들 경로 및 MA, 레버리지 계산, 워크포워드 검증.

## Deploy
1. https://share.streamlit.io/ 에 GitHub 계정으로 로그인.
2. Create app → GitHub 저장소 배포.
3. Repository: `foobe1225/ndx-forecast-engine`, Branch: `main`, Main file path: `app.py`.
4. Python 3.12 권장. Deploy.
5. 개인용이면 앱 접근 권한을 비공개로 설정.

로컬 실행: `pip install -r requirements.txt` → `streamlit run app.py`.

Yahoo Finance 비공식 데이터 조회는 호스팅 환경에서 실패할 수 있습니다. 실패 시 CSV 또는 명시된 가상 데모를 선택하세요. 미국 당일 봉은 제외하며 30분 캐시를 사용합니다. CSV는 앱에서 디스크에 쓰지 않으나 클라우드 서버에서 처리됩니다. 현재 예측은 과거 표본 빈도이며 보정된 확률이 아닙니다. 매크로 지표는 별도 조회이며 아직 예측에 반영되지 않습니다. 계정 인증 및 영구 저장은 앱에 자체 구현되지 않았습니다. 투자 권유가 아닙니다.
