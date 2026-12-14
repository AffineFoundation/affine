#!/bin/bash
exec ssh -p $SSH_PORT -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=/home/box/.lium/known_hosts/ID_REDACTED -o IdentitiesOnly=yes -i /home/box/.ssh/id_ed25519 -o ServerAliveInterval=30 -o ConnectTimeout=30 root@NODE_IP_REDACTED "$@"
