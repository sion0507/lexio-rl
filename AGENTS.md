## Agent skills

### Issue tracker

이슈는 GitHub Issues에서 관리 (`gh` CLI, remote 연결 후 동작). See `docs/agents/issue-tracker.md`.

### Triage labels

기본 다섯 라벨 사용 (needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: 루트 `CONTEXT.md` + `docs/adr/`, 기존 결정 기록은 `docs/decisions.md`. See `docs/agents/domain.md`.

## 작업 규칙

- 이슈 작업 브랜치는 `이슈번호-짧은설명` 형식으로 만든다. 예를 들어 `4-project-skeleton`을 사용한다.
- 커밋 메시지는 `feat:`, `fix:`, `docs:`, `test:`, `chore:` 중 하나로 시작한다.
- 새 결정이 생기면 `docs/decisions.md`에 `D-xx` 번호를 붙여 기록한다.
