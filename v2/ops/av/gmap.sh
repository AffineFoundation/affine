nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader > /tmp/g
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader | while IFS=, read b p m; do
 b=$(echo $b | tr -d ' '); p=$(echo $p | tr -d ' ')
 gi=$(grep -i "$b" /tmp/g | cut -d, -f1)
 pin=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep '^SN120_PIN_GPU=' | cut -d= -f2)
 echo "gpu$gi pin=$pin pid=$p $m"
done | sort
