#!/bin/bash
exec ssh -o ConnectTimeout=15 -o BatchMode=yes -p $SSH_PORT -i /home/box/.ssh/id_ed25519 -o IdentitiesOnly=yes -o ForwardAgent=no -o UserKnownHostsFile=/home/box/.lium/known_hosts/ID_REDACTED -o StrictHostKeyChecking=yes root@NODE_IP_REDACTED "$@"
