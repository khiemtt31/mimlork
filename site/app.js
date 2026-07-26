(() => {
  "use strict";

  const data = window.MIMLORK_DEMO_DATA;
  const scenarioList = document.querySelector("#scenarioList");
  const resultImage = document.querySelector("#resultImage");
  const resultName = document.querySelector("#resultName");
  const resultScore = document.querySelector("#resultScore");
  const ranking = document.querySelector("#ranking");
  const status = document.querySelector("#matcherStatus");
  const statusWrap = status?.closest(".status");
  const resultPanel = document.querySelector(".result-panel");
  const cameraFrame = document.querySelector(".camera-frame");

  if (
    !data ||
    !Array.isArray(data.memes) ||
    !Array.isArray(data.scenarios) ||
    !scenarioList ||
    !resultImage ||
    !resultName ||
    !resultScore ||
    !ranking ||
    !status ||
    !statusWrap ||
    !resultPanel ||
    !cameraFrame
  ) {
    document.documentElement.dataset.demoState = "unavailable";
    return;
  }

  const memes = new Map(data.memes.map((meme) => [meme.id, meme]));
  let selectedScenario = null;
  let matchTimer = null;

  const formatScore = (score) => `${Math.round(score * 100)}%`;

  const renderResult = (scenario) => {
    const matches = scenario.matches
      .map((match) => ({ ...match, meme: memes.get(match.id) }))
      .filter((match) => match.meme);

    if (!matches.length) {
      status.textContent = "No demo match";
      return;
    }

    const winner = matches[0];
    resultImage.src = winner.meme.file;
    resultImage.alt = `${winner.meme.name}, the top illustrative match`;
    resultName.textContent = winner.meme.name;
    resultScore.textContent = formatScore(winner.score);
    ranking.replaceChildren(
      ...matches.map((match, index) => {
        const item = document.createElement("li");
        const position = document.createElement("span");
        const detail = document.createElement("span");
        const name = document.createElement("span");
        const track = document.createElement("span");
        const fill = document.createElement("span");
        const score = document.createElement("span");

        position.className = "rank-index";
        position.textContent = String(index + 1).padStart(2, "0");
        name.textContent = match.meme.name;
        track.className = "rank-track";
        fill.className = "rank-fill";
        fill.style.width = formatScore(match.score);
        track.append(fill);
        detail.append(name, track);
        score.className = "rank-score";
        score.textContent = match.score.toFixed(2);
        item.append(position, detail, score);
        return item;
      }),
    );
    status.textContent = "Match found";
    statusWrap.classList.remove("is-matching");
    resultPanel.classList.remove("is-loading");
    cameraFrame.classList.remove("is-scanning");
  };

  const selectScenario = (scenario) => {
    if (selectedScenario?.id === scenario.id && !matchTimer) {
      return;
    }
    selectedScenario = scenario;
    scenarioList.querySelectorAll("button").forEach((button) => {
      button.setAttribute(
        "aria-pressed",
        String(button.dataset.scenarioId === scenario.id),
      );
    });

    window.clearTimeout(matchTimer);
    resultPanel.classList.add("is-loading");
    statusWrap.classList.add("is-matching");
    cameraFrame.classList.remove("is-scanning");
    void cameraFrame.offsetWidth;
    cameraFrame.classList.add("is-scanning");
    cameraFrame.dataset.pose = scenario.id;
    status.textContent = "Comparing vectors";

    matchTimer = window.setTimeout(() => {
      matchTimer = null;
      renderResult(scenario);
    }, 520);
  };

  const buttons = data.scenarios.map((scenario) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = scenario.label;
    button.dataset.scenarioId = scenario.id;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => selectScenario(scenario));
    return button;
  });
  scenarioList.replaceChildren(...buttons);

  if (data.scenarios.length) {
    selectScenario(data.scenarios[0]);
  }
})();
