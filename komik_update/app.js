const STORAGE_KEY = "komikTrackerReadStateV1";
const WIB_TIMEZONE = "Asia/Jakarta";
const ANIME_EPISODE_BASE_DATE = "2026-04-01";
const ANIME_CONFIGS = [
  {
    slug: "tongari-boushi-atelier",
    title: "Tongari Boushi Atelier",
    streamingUrl: "https://otakudesu.blog/anime/tongari-boushi-atelier-sub-indo/",
    releaseDay: "tuesday",
  },
  {
    slug: "marratoxin",
    title: "Marratoxin",
    streamingUrl: "https://otakudesu.blog/anime/marratoxin-sub-indo/",
    releaseDay: "wednesday",
  },
  {
    slug: "dorohedo-s2",
    title: "Dorohedo S2",
    streamingUrl: "https://otakudesu.blog/anime/dorohedo-s2-sub-indo/",
    releaseDay: "thursday",
  },
  {
    slug: "nippon-sangoku",
    title: "Nippon Sangoku",
    streamingUrl: "https://otakudesu.blog/anime/nippon-sangoku-sub-indo/",
    releaseDay: "monday",
  },
  {
    slug: "yomi-tsugai",
    title: "Yomi Tsugai",
    streamingUrl: "https://otakudesu.blog/anime/yomi-tsugai-sub-indo/",
    releaseDay: "sunday",
  },
];
const WEEKDAY_INDEX = {
  sunday: 0,
  monday: 1,
  tuesday: 2,
  wednesday: 3,
  thursday: 4,
  friday: 5,
  saturday: 6,
};

const state = {
  mangaList: [],
  selectedMangaId: null,
  readState: loadReadState(),
};

const elements = {
  statusMessage: document.getElementById("statusMessage"),
  comicCards: document.getElementById("comicCards"),
  detailSection: document.getElementById("detailSection"),
  detailTitle: document.getElementById("detailTitle"),
  chapterList: document.getElementById("chapterList"),
  closeDetailBtn: document.getElementById("closeDetailBtn"),
};

elements.closeDetailBtn.addEventListener("click", () => {
  state.selectedMangaId = null;
  renderCards();
  renderDetail();
});

function loadReadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return {};
    }
    const parsed = JSON.parse(raw);
    return typeof parsed === "object" && parsed ? parsed : {};
  } catch (_error) {
    return {};
  }
}

function saveReadState() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.readState));
}

function getReadMap(mangaId) {
  if (!state.readState[mangaId]) {
    state.readState[mangaId] = {};
  }
  return state.readState[mangaId];
}

function isChapterRead(mangaId, chapterNumber) {
  const readMap = getReadMap(mangaId);
  return Boolean(readMap[chapterNumber]);
}

function getEarliestUnreadChapter(manga) {
  const unread = manga.chapters.filter((chapter) => !isChapterRead(manga.id, chapter.number));
  if (unread.length === 0) {
    return null;
  }

  if (manga.type === "anime") {
    unread.sort((a, b) => b.number - a.number);
  } else {
    unread.sort((a, b) => a.number - b.number);
  }
  return unread[0];
}

function setStatusMessage(text, isError = false) {
  elements.statusMessage.textContent = text;
  elements.statusMessage.style.color = isError ? "#b91c1c" : "#1f2937";
}

function getAnimeCoverPath(slug) {
  const normalizedSlug = slug.replace(/-sub-indo$/i, "");
  const coverBySlug = {
    "tongari-boushi-atelier": "atelier.png",
    "nippon-sangoku": "nippon.png",
    "yomi-tsugai": "yomi.png",
    "dorohedo-s2": "dorohedoro.png",
    marratoxin: "marratoxin.png",
  };
  const coverFile = coverBySlug[normalizedSlug] || `${normalizedSlug}.png`;
  return `./covers_anime/${coverFile}`;
}

function parseIsoDateToUTC(isoDate) {
  const [year, month, day] = isoDate.split("-").map(Number);
  return new Date(Date.UTC(year, month - 1, day));
}

function getCurrentWIBDate() {
  const formatter = new Intl.DateTimeFormat("en-CA", {
    timeZone: WIB_TIMEZONE,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  });
  const [{ value: year }, , { value: month }, , { value: day }] = formatter.formatToParts(new Date());
  return new Date(Date.UTC(Number(year), Number(month) - 1, Number(day)));
}

function countEpisodesBySchedule(baseDate, currentDate, releaseDay) {
  if (!releaseDay) {
    return 0;
  }

  const targetWeekday = WEEKDAY_INDEX[releaseDay.toLowerCase()];
  if (typeof targetWeekday !== "number" || currentDate < baseDate) {
    return 0;
  }

  let count = 0;
  const cursor = new Date(baseDate.getTime());
  while (cursor <= currentDate) {
    if (cursor.getUTCDay() === targetWeekday) {
      count += 1;
    }
    cursor.setUTCDate(cursor.getUTCDate() + 1);
  }
  return count;
}

function buildAnimeEpisodes(streamingUrl, episodeCount) {
  return Array.from({ length: episodeCount }, (_, index) => {
    const episodeNumber = episodeCount - index;
    return {
      number: episodeNumber,
      title: `Episode ${episodeNumber}`,
      url: streamingUrl,
    };
  });
}

function getAnimeEntries() {
  const baseDate = parseIsoDateToUTC(ANIME_EPISODE_BASE_DATE);
  const currentWIBDate = getCurrentWIBDate();
  return ANIME_CONFIGS.map((anime) => {
    const episodeCount = countEpisodesBySchedule(baseDate, currentWIBDate, anime.releaseDay);
    return {
      id: `anime-${anime.slug}`,
      type: "anime",
      title: anime.title,
      cover: getAnimeCoverPath(anime.slug),
      streamingUrl: anime.streamingUrl,
      chapters: buildAnimeEpisodes(anime.streamingUrl, episodeCount),
    };
  });
}

function renderCards() {
  elements.comicCards.innerHTML = "";

  const orderedMangaList = state.mangaList
    .map((manga, index) => ({ manga, index }))
    .sort((leftEntry, rightEntry) => {
      const leftHasUnread = Boolean(getEarliestUnreadChapter(leftEntry.manga));
      const rightHasUnread = Boolean(getEarliestUnreadChapter(rightEntry.manga));

      if (leftHasUnread === rightHasUnread) {
        return leftEntry.index - rightEntry.index;
      }

      return leftHasUnread ? -1 : 1;
    })
    .map((entry) => entry.manga);

  orderedMangaList.forEach((manga) => {
    const card = document.createElement("article");
    card.className = "comic-card";
    if (state.selectedMangaId === manga.id) {
      card.classList.add("active");
    }
    const hasChapters = Array.isArray(manga.chapters) && manga.chapters.length > 0;

    if (hasChapters) {
      card.addEventListener("click", () => openDetail(manga.id));
    }

    const title = document.createElement("h3");
    title.textContent = manga.title;

    const typeBadge = document.createElement("span");
    typeBadge.className = manga.type === "anime" ? "entry-type entry-type-anime" : "entry-type entry-type-comic";
    typeBadge.textContent = manga.type === "anime" ? "Anime" : "Komik";

    const cover = document.createElement("img");
    cover.className = "comic-cover";
    cover.src = manga.cover;
    cover.alt = `Cover ${manga.title}`;
    cover.loading = "lazy";

    const chapterButton = document.createElement("a");
    chapterButton.className = "primary-link";
    chapterButton.target = "_blank";
    chapterButton.rel = "noopener noreferrer";

    const latestUnread = getEarliestUnreadChapter(manga);
    if (latestUnread) {
      chapterButton.href = latestUnread.url;
      chapterButton.textContent =
        manga.type === "anime" ? `Tonton ${latestUnread.title}` : `Baca ${latestUnread.title}`;
    } else {
      chapterButton.href = "#";
      chapterButton.classList.add("disabled");
      chapterButton.textContent =
        manga.type === "anime" ? "Semua episode sudah ditonton" : "Semua chapter sudah dibaca";
    }

    chapterButton.addEventListener("click", (event) => {
      event.stopPropagation();
    });

    card.appendChild(title);
    card.appendChild(typeBadge);
    card.appendChild(cover);
    card.appendChild(chapterButton);
    elements.comicCards.appendChild(card);
  });
}

function openDetail(mangaId) {
  state.selectedMangaId = mangaId;
  renderCards();
  renderDetail();
}

function toggleChapterRead(mangaId, chapterNumber) {
  const readMap = getReadMap(mangaId);
  const isRead = Boolean(readMap[chapterNumber]);
  if (isRead) {
    delete readMap[chapterNumber];
  } else {
    readMap[chapterNumber] = true;
  }

  saveReadState();
  renderCards();
  renderDetail();
}

function playReadBurstAnimation(row, button, onComplete) {
  button.disabled = true;
  row.classList.add("chapter-item-burst");
  button.classList.add("reading-burst");

  window.setTimeout(() => {
    onComplete();
  }, 420);
}

function renderDetail() {
  const manga = state.mangaList.find((item) => item.id === state.selectedMangaId);
  if (!manga) {
    elements.detailTitle.textContent = "Daftar Chapter";
    elements.chapterList.innerHTML = '<li class="chapter-empty">Pilih komik di panel kiri untuk melihat daftar chapter.</li>';
    return;
  }

  elements.detailTitle.textContent = `Daftar Chapter - ${manga.title}`;
  elements.chapterList.innerHTML = "";

  manga.chapters.forEach((chapter) => {
    const row = document.createElement("li");
    row.className = "chapter-item";

    const link = document.createElement("a");
    link.className = "chapter-link";
    link.href = chapter.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = chapter.title;

    const actionWrap = document.createElement("div");
    actionWrap.className = "chapter-actions";

    const toggleButton = document.createElement("button");
    const read = isChapterRead(manga.id, chapter.number);
    toggleButton.className = read ? "mark-unread" : "mark-read";
    const watchedLabel = manga.type === "anime" ? "Tandai sudah ditonton" : "Tandai sudah dibaca";
    const doneLabel = manga.type === "anime" ? "Ditonton" : "Dibaca";
    toggleButton.textContent = read ? doneLabel : watchedLabel;
    toggleButton.type = "button";
    toggleButton.addEventListener("click", () => {
      if (read) {
        toggleChapterRead(manga.id, chapter.number);
        return;
      }

      playReadBurstAnimation(row, toggleButton, () => {
        toggleChapterRead(manga.id, chapter.number);
      });
    });

    actionWrap.appendChild(toggleButton);
    row.appendChild(link);
    row.appendChild(actionWrap);
    elements.chapterList.appendChild(row);
  });

}

async function loadMangaData() {
  try {
    setStatusMessage("Memuat data komik...");
    const response = await fetch("/api/manga");
    if (!response.ok) {
      throw new Error(`Gagal mengambil data (${response.status})`);
    }

    const payload = await response.json();
    const apiManga = Array.isArray(payload.data) ? payload.data : [];
    const animeEntries = getAnimeEntries();
    state.mangaList = [...apiManga, ...animeEntries];

    renderCards();
    renderDetail();

    if (state.mangaList.length === 0) {
      setStatusMessage("Tidak ada komik yang berhasil dimuat.", true);
      return;
    }

    const errorCount = Array.isArray(payload.errors) ? payload.errors.length : 0;
    if (errorCount > 0) {
      setStatusMessage(`Sebagian data gagal dimuat (${errorCount} komik).`, true);
    } else {
      setStatusMessage("");
    }
  } catch (error) {
    state.mangaList = [];
    renderCards();
    renderDetail();
    setStatusMessage(error.message || "Terjadi kesalahan saat memuat data.", true);
  }
}

loadMangaData();
