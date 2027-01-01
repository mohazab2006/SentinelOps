"""SentinelOps on real DNS servers, run as containers on one machine.

``keeper`` and ``traffic`` run in the lab's DNS and traffic containers and use
only the standard library. ``observe`` and ``watch`` connect the agents to the
lab. ``live/README.md`` explains how it fits together.
"""
