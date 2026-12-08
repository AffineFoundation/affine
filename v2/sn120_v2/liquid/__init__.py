"""Undeployed one-GPU liquid evaluation; no production journal loop.

Only the trusted orchestrator owns signing and rental side effects. Pod records
are unsigned inputs until their exact job identity is verified and countersigned.
"""
