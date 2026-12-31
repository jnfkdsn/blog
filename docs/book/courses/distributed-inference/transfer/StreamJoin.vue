<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["音 8 · 画 2","音 9 · 画 2","音 13 · 画 2","音 13 · 画 3","结束 · 16 和 4"]
const a=computed(()=>[8,9,13,13,16][pick.value])
const v=computed(()=>[2,2,2,3,4][pick.value])
const stable=computed(()=>a.value-(pick.value===4?0:1))
const k=computed(()=>Math.min(v.value,Math.floor(stable.value/4)))
</script>

<template>
  <figure class="di cp ep" data-demo="StreamJoin">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">每列 40 ms · 一帧画面需要四项音频</div>
    <div class="cells" style="--n:4">
      <div v-for="j in 4" :key="j" :class="{on:j<=k}">
        画 {{j<=v?'✓':'·'}}
        <div v-for="i in 4" :key="i" :class="{mark:4*j-4+i===a&&pick!==4}">
          {{4*j-4+i<=stable?'稳':4*j-4+i===a?'等':'·'}}
        </div>
      </div>
    </div>
    <div class="readout" aria-live="polite">稳定音频 {{stable}} 帧，可交付 {{k}} 组。{{pick===2?'视频限制了进度。':pick===4?'流已结束，末尾可补零。':''}}</div>
    <figcaption>前四项是录音过程中，最后一项已确认结束。点表示尚未收到，等表示右侧输入尚缺。</figcaption>
  </figure>
</template>
