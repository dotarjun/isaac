import { createEmbedding } from '@utils/create_embedding';
import { getDbInstance } from '@utils/pgClient';
import { NextApiRequest, NextApiResponse } from 'next';

function toSql(value) {
	if (!Array.isArray(value)) {
		throw new Error('expected array');
	}
	return JSON.stringify(value);
}

export default async function handler(
	req: NextApiRequest,
	res: NextApiResponse,
) {
	const { prompt, uploadId } = req.body as {
		prompt: string;
		uploadId: string;
	};

	try {
		const input = {
			input: prompt,
			model: 'text-embedding-ada-002',
		};

		const db = getDbInstance(); // Initialize the database connection

		// Get upload_id from query parameters

		if (!uploadId) {
			return res
				.status(400)
				.json({ error: 'Missing uploadId query parameter' });
		}

		const embedding = await createEmbedding(input);
		const documents = await db.query(
			`
            WITH scored_documents AS (
                SELECT
                    *,
                    ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', $1)) AS lexical_rank,
                    embedding <-> vector($3) AS vector_distance
                FROM document_embeddings
                WHERE upload_id = $2
            )
            SELECT *
            FROM scored_documents
            ORDER BY vector_distance - (CASE WHEN lexical_rank > 0 THEN 0.15 ELSE 0 END)
            LIMIT 8
            `,
			[prompt, uploadId, toSql(embedding)],
		);
		console.log({ documents });

		res.json(documents);
	} catch (error) {
		console.error(error);
		res.status(500).send('Server Error');
	}
}
