"""Bounded, create-only tool calls. Each ensure call represents a fresh goal."""
from policy import CostPolicy


def ensure(key, inspect, create_if_absent, *, budget=6, policy=None):
    """inspect(key) returns match, absent, conflict or read_unknown.
    create_if_absent(key) must atomically reject existing keys. It returns
    committed, rejected or write_unknown. TimeoutError indicates a lost reply.
    """
    if not isinstance(key, str) or not key.strip() or type(budget) is not int or budget < 1:
        raise ValueError('Expected a non-empty key and positive integer budget')
    policy = policy if policy is not None else CostPolicy()
    policy.forget(key)
    evidence = None
    calls = []
    status = 'deferred'
    try:
        for index in range(budget):
            action = policy.decide(key, budget-index)
            if action in ('ready', 'defer'):
                break
            if action == 'apply':
                if evidence != 'absent':
                    status = 'blocked'
                    break
                try:
                    event = create_if_absent(key)
                except TimeoutError:
                    event = 'write_unknown'
                if event not in ('committed', 'write_unknown', 'rejected'):
                    raise ValueError('Invalid write response')
                evidence = None
            elif action == 'inspect':
                try:
                    event = inspect(key)
                except TimeoutError:
                    event = 'read_unknown'
                if event not in ('match', 'absent', 'conflict', 'read_unknown'):
                    raise ValueError('Invalid inspection response')
                evidence = event
            else:
                raise ValueError('Unsupported action')
            calls.append((action, event))
            if event == 'conflict':
                status = 'conflict'
                break
            if event in ('match', 'committed'):
                status = 'confirmed'
                break
            policy.observe(key, 'invalidate' if event == 'rejected' else event)
    finally:
        policy.forget(key)
    return dict(key=key, status=status, calls=calls)
