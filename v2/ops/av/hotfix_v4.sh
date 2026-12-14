# v4 stage-recipe hotfix: frozen batch stage recipes must use the pod-local recipe (local image/code pins), as the trainer does
F=/root/liq/code/v2/sn120_v2/liquid/runner.py
grep -q "stage_recipes(self.local.recipe)" $F || sed -i 's/self.batch.stage_recipes(self.params.recipe))/self.batch.stage_recipes(self.local.recipe))/' $F
grep -c "stage_recipes(self.local.recipe)" $F
