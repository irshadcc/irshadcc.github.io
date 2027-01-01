import type { CollectionEntry } from "astro:content";
import { readingTime } from "../site";

export type FolderTone =
	| "ochre"
	| "slate"
	| "sage"
	| "terracotta"
	| "plum"
	| "stone";

export type FolderEmblem =
	| "ml"
	| "compilers"
	| "math"
	| "cuda"
	| "distributed"
	| "frameworks"
	| "network"
	| "inference"
	| "systems"
	| "code"
	| "recsys"
	| "algorithms"
	| "database"
	| "gpu"
	| "physics"
	| "python"
	| "finance"
	| "quantum"
	| "default";

export interface DraftPostItem {
	id: string;
	title: string;
	description: string;
	date: Date;
	updated?: Date;
	tags: string[];
	minutes: number;
	folderSlug: string;
	folderName: string;
	tone: FolderTone;
}

export interface DraftFolder {
	slug: string;
	name: string;
	tone: FolderTone;
	emblem: FolderEmblem;
	sheets: 1 | 2 | 3;
	posts: DraftPostItem[];
	latestDate: Date;
	oldestDate: Date;
}

interface TopicMeta {
	label: string;
	tone: FolderTone;
	emblem: FolderEmblem;
}

const TOPIC_META: Record<string, TopicMeta> = {
	"machine learning": {
		label: "Machine Learning",
		tone: "ochre",
		emblem: "ml",
	},
	compilers: {
		label: "Compilers",
		tone: "slate",
		emblem: "compilers",
	},
	math: {
		label: "Math",
		tone: "ochre",
		emblem: "math",
	},
	cuda: {
		label: "CUDA",
		tone: "sage",
		emblem: "cuda",
	},
	"distributed training": {
		label: "Distributed Training",
		tone: "sage",
		emblem: "distributed",
	},
	"dl frameworks": {
		label: "DL Frameworks",
		tone: "plum",
		emblem: "frameworks",
	},
	"distributed systems": {
		label: "Distributed Systems",
		tone: "terracotta",
		emblem: "network",
	},
	inference: {
		label: "Inference",
		tone: "terracotta",
		emblem: "inference",
	},
	systems: {
		label: "Systems",
		tone: "slate",
		emblem: "systems",
	},
	"c++/python": {
		label: "C++ / Python",
		tone: "stone",
		emblem: "code",
	},
	"recommendation systems": {
		label: "Recommendation Systems",
		tone: "plum",
		emblem: "recsys",
	},
	algorithms: {
		label: "Algorithms",
		tone: "ochre",
		emblem: "algorithms",
	},
	databases: {
		label: "Databases",
		tone: "terracotta",
		emblem: "database",
	},
	gpu: {
		label: "GPU",
		tone: "sage",
		emblem: "gpu",
	},
	physics: {
		label: "Physics",
		tone: "plum",
		emblem: "physics",
	},
	python: {
		label: "Python",
		tone: "stone",
		emblem: "python",
	},
	"quantitative finance": {
		label: "Quantitative Finance",
		tone: "ochre",
		emblem: "finance",
	},
	"quantum computing": {
		label: "Quantum Computing",
		tone: "plum",
		emblem: "quantum",
	},
};

const FALLBACK_TONES: FolderTone[] = [
	"ochre",
	"slate",
	"sage",
	"terracotta",
	"plum",
	"stone",
];

function slugify(value: string): string {
	return value
		.toLowerCase()
		.replace(/\+\+/g, "pp")
		.replace(/[^a-z0-9]+/g, "-")
		.replace(/^-+|-+$/g, "");
}

function resolveTopic(rawTag: string | undefined): {
	key: string;
	label: string;
	tone: FolderTone;
	emblem: FolderEmblem;
} {
	if (!rawTag) {
		return {
			key: "uncategorized",
			label: "Uncategorized",
			tone: "stone",
			emblem: "default",
		};
	}

	const key = rawTag.trim().toLowerCase();
	const known = TOPIC_META[key];
	if (known) {
		return { key, ...known };
	}

	let hash = 0;
	for (let i = 0; i < key.length; i++) {
		hash = (hash * 31 + key.charCodeAt(i)) >>> 0;
	}
	return {
		key,
		label: rawTag.trim(),
		tone: FALLBACK_TONES[hash % FALLBACK_TONES.length],
		emblem: "default",
	};
}

export function resolvePostTopic(tags: string[]): {
	slug: string;
	label: string;
	tone: FolderTone;
	emblem: FolderEmblem;
} {
	const primaryTag = tags.find((tag) => tag !== "Draft");
	const topic = resolveTopic(primaryTag);
	return {
		slug: slugify(topic.label) || "uncategorized",
		label: topic.label,
		tone: topic.tone,
		emblem: topic.emblem,
	};
}

export function groupDraftPostsIntoFolders(posts: CollectionEntry<"posts">[]): {
	folders: DraftFolder[];
	allPosts: DraftPostItem[];
} {
	const groups = new Map<
		string,
		{
			slug: string;
			name: string;
			tone: FolderTone;
			emblem: FolderEmblem;
			posts: DraftPostItem[];
		}
	>();

	const allPosts: DraftPostItem[] = [];

	for (const post of posts) {
		const primaryTag = post.data.tags.find((tag) => tag !== "Draft");
		const topic = resolveTopic(primaryTag);
		const slug = slugify(topic.label) || "uncategorized";

		const item: DraftPostItem = {
			id: post.id,
			title: post.data.title,
			description: post.data.description,
			date: post.data.date,
			updated: post.data.updated,
			tags: post.data.tags.filter((tag) => tag !== "Draft"),
			minutes: readingTime(post.body),
			folderSlug: slug,
			folderName: topic.label,
			tone: topic.tone,
		};
		allPosts.push(item);

		const existing = groups.get(topic.key);
		if (existing) {
			existing.posts.push(item);
		} else {
			groups.set(topic.key, {
				slug,
				name: topic.label,
				tone: topic.tone,
				emblem: topic.emblem,
				posts: [item],
			});
		}
	}

	const folders: DraftFolder[] = [...groups.values()]
		.map((group) => {
			group.posts.sort((a, b) => b.date.getTime() - a.date.getTime());
			const count = group.posts.length;
			const sheets: 1 | 2 | 3 = count >= 8 ? 3 : count >= 3 ? 2 : 1;
			return {
				...group,
				sheets,
				latestDate: group.posts[0].date,
				oldestDate: group.posts[group.posts.length - 1].date,
			};
		})
		.sort((a, b) => {
			if (b.posts.length !== a.posts.length) {
				return b.posts.length - a.posts.length;
			}
			return a.name.localeCompare(b.name);
		});

	return { folders, allPosts };
}
