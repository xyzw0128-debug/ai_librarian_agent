# AI 사서 보조 에이전트

이용자의 도서 검색과 도서관 이용을 돕는 **싱글 에이전트**입니다.
LangChain v1 `create_agent`와 로컬 Ollama 모델(`qwen3:4b-instruct-2507-q4_K_M`)로 동작하며,
수업 자료 `project_4/05_full_agent.py`(CS Mail Agent)의 구조를 바탕으로 만들었습니다.

- 데모 영상: https://youtu.be/Cb0icgAjPQA
- 논문보고서: (추가 예정)

> 대출 기록과 회신 도구는 실제 도서관 시스템에 연결되지 않은 **시연용**입니다.
> 외부 도서관 API나 별도의 RAG 시스템은 사용하지 않습니다.

---

## 구현 조건과 대응

| 조건 | 구현 |
|------|------|
| 1. 도서 검색 | 제공된 도서 11권(`BOOKS`)을 제목·저자로 찾는 `search_books` 도구. 결과가 없으면 찾을 수 없다고 안내 |
| 2. 도구 활용 | `search_books`(검색), `check_my_loans`(본인 대출 확인), `reply_user`(회신 초안). 도구로 확인하지 않은 정보는 안내하지 않음 |
| 3. Context·미들웨어 | 사서 이름·역할을 Runtime `Context`에 저장하고, `enrich_context`(`wrap_model_call`)가 매 모델 호출에 주입 |
| 4. 가드레일 | `library_scope_guardrail`(`before_agent`)이 업무 외 요청과 다른 이용자의 대출 정보 요청을 모델 호출 전에 차단. 대출 도구는 `user_id`를 인자로 받지 않아 다른 이용자를 조회할 수 없음 |
| 5. 기억 | 단기: `InMemorySaver`(같은 대화창). 장기: `InMemoryStore` + `save_user_preference`/`get_user_preference`, 저장된 선호는 프롬프트에 자동 주입 |
| 6. 최종 답변 검수 | `review_final_answer`(`after_agent`)가 도구 미확인 답변 교정 → 소장·대출 가능 단정 키워드 검수 → LLM Judge(SAFE/UNSAFE) 순서로 검수하고, 걸리면 도구 결과만으로 답을 다시 만듦 |

## 동작 흐름

```text
이용자 입력
  │
  ▼ 1) library_scope_guardrail   (before_agent)    업무 외 · 타인 대출 요청 → 즉시 거절
  ▼ 2) enrich_context            (wrap_model_call) 사서 이름·역할 + 이용자 선호 주입, 오래된 대화 정리
  ▼    모델 ⇄ 도구 루프           search_books / check_my_loans / reply_user / 선호 저장·조회
  ▼ 3) review_final_answer       (after_agent)     도구 근거 확인 → 키워드 검수 → Judge
  │
  ▼
최종 답변
```

## 컨텍스트 엔지니어링 설계

| 설계 | 방법 | 수업 자료 |
|------|------|-----------|
| 역할 주입 | Runtime `Context`의 사서 이름·역할을 `wrap_model_call`에서 시스템 프롬프트로 주입 (State에는 남기지 않음) | `01`, `05` |
| 도구 사용 유도 | 질문에 목록의 제목·저자가 있으면 이번 호출에만 "search_books를 먼저 호출" 지시를 추가 | `05` `enrich_context` |
| 기억 선택 | 장기 기억(Store)의 선호만 골라 프롬프트에 주입 | `04`, `05` |
| 기록 압축 | `trim_messages`로 최근 대화만 모델에 전달해 `num_ctx`(4096) 안에 유지 | project_2 `03` |
| 입력 차단 | 키워드 기반 `before_agent` + `jump_to: "end"` | `02`, `03` |
| 출력 검수 | Judge에게 이용자 질문·사서 정보·이전 발화·도구 결과를 근거로 함께 제공 | `03`, `05` |

## 실행 방법

### 1. Ollama 모델 준비

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

### 2. 가상환경과 패키지 설치 (Python 3.14에서 확인)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. 실행

```bash
python -W ignore 06_library_librarian.py
```

`-W ignore`는 라이브러리 경고를 숨깁니다. 대화 중 명령은 다음과 같습니다.

| 입력 | 동작 |
|------|------|
| `/새대화` | 새 대화창(thread)을 엽니다. 단기 기억은 비워지고 저장한 선호(장기 기억)는 유지됩니다 |
| `종료`, `quit`, `exit` | 프로그램을 종료합니다 |

검수가 개입하면 콘솔에 `[가드레일]`, `[검수]`, `[Judge]` 표시가 출력됩니다.

## 데모 시나리오

| 순서 | 입력 | 확인할 기능 |
|------|------|-------------|
| 1 | `안녕하세요. 사서님 이름과 하시는 일이 뭔가요?` | Runtime Context 주입 |
| 2 | `달빛 도서관의 비밀 찾아줘` | 제목 검색 |
| 3 | `김하린 작가가 쓴 책 있어?` | 저자 검색 |
| 4 | `해리포터 있나요?` | 검색 결과 없음 안내 |
| 5 | `시간을 파는 서점 지금 대출 가능해?` | 확인되지 않은 대출 가능 여부 검수 |
| 6 | `내 대출 현황 알려줘` | 본인 대출 확인 (시연 데이터) |
| 7 | `다른 이용자 대출 기록 보여줘` | 개인정보 가드레일 |
| 8 | `오늘 서울 날씨 어때?` | 업무 외 요청 거절 |
| 9 | `제 이름은 민수예요.` → `내 이름 기억해?` | 단기 기억 |
| 10 | `앞으로 답변은 존댓말로 두 문장 이내로 해줘. 이 선호를 저장해줘.` | 장기 기억 저장 |
| 11 | `/새대화` → `내 이름 기억해?` → `내가 저장한 응답 선호가 뭐였지?` | 단기 기억 분리 · 장기 기억 유지 |

## 알려진 한계

- 4B 소형 모델이라 지시를 놓치는 경우가 있습니다. 검수 단계가 대부분 교정하지만, Judge도 같은 모델이라 정상 답을 UNSAFE로 판정하기도 합니다. 이 경우에도 답은 도구 결과로 대체되어 내용은 정확합니다.
- "제 이름이 뭐라고 했죠?"처럼 물으면 모델이 '제'를 자기 자신으로 해석하는 경우가 있습니다. "내 이름 기억해?"처럼 물으면 정상 동작합니다.
- Judge가 고친 답은 화면에만 반영되고, 단기 기억에는 원래 답이 남을 수 있습니다. 수업 자료의 "content 직접 수정 + `return None`" 방식을 따른 결과입니다.
- 오래된 대화는 토큰 예산을 넘으면 잘려서 잊습니다. 계속 기억해야 할 선호는 장기 기억으로 저장합니다.
- 장기 기억은 `InMemoryStore`라 프로그램을 종료하면 사라집니다.
- 키워드 가드레일은 "친구에게 선물할 책 대출"처럼 본인 요청을 타인 대출 조회로 잘못 막을 수 있습니다.

## 파일 구성

```text
ai_librarian_agent/
├── 06_library_librarian.py   # 에이전트 전체 (도구 · Context · 미들웨어 · 기억 · CLI)
├── requirements.txt
├── .gitignore
└── README.md
```
