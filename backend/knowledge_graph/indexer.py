from __future__ import annotations

import json
import re
from itertools import chain
from typing import Any

import plotly.graph_objects as go
from dotenv import find_dotenv, load_dotenv
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.graph_stores import ChunkNode
from llama_index.core.graph_stores.types import (
    KG_NODES_KEY,
    KG_RELATIONS_KEY,
    TRIPLET_SOURCE_KEY,
    VECTOR_SOURCE_KEY,
    EntityNode,
    Relation,
)
from llama_index.core.indices import PropertyGraphIndex
from llama_index.core.indices.property_graph import ImplicitPathExtractor
from llama_index.core.indices.property_graph.sub_retrievers.vector import (
    VectorContextRetriever,
)
from llama_index.core.schema import (
    MetadataMode,
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.vector_stores.simple import SimpleVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.pinecone import PineconeVectorStore

try:
    import networkx as nx
except ImportError:
    nx = None

try:
    from llama_index.vector_stores.redis import RedisVectorStore
except ImportError:
    pass
from tqdm import tqdm

from backend.configs.constants import (
    MAX_DOCUMENTS_TO_INDEX,
    MAX_TOKEN_COUNTS_PER_CALL,
    SPRING_LAYOUT_ITERATIONS,
    SPRING_LAYOUT_K,
    TEST_SOURCES,
)
from backend.configs.enums import (
    KnowledgeGraphEntity,
    KnowledgeGraphRelation,
    StorageType,
)
from backend.configs.paths import PathSettings
from backend.configs.search import KnowledgeGraphSearchSettings
from backend.knowledge_graph.custom_types import CustomEntityNode
from backend.utils.helpers import (
    clean_json_markdown,
    logger,
    make_json_serializable,
    require_dependency,
)
from backend.workflows.agents.retrieval_diagnostics import observe_legacy_retriever

load_dotenv(find_dotenv())

NETWORKX_REQUIRED_ERROR = "networkx is required for legacy graph processing/visualization. Install the scripts dependency group."


class KnowledgeGraphIndexer:
    """Manages knowledge graph indexing, processing, and retrieval operations.

    This class handles the creation, processing, and querying of property graph indexes,
    including implicit graph processing, entity/relation extraction, and vector embeddings.
    """

    def __init__(
        self,
        storage_context: StorageContext,
        path_settings: PathSettings,
        document_storage_type: StorageType,
        kg_search_settings: KnowledgeGraphSearchSettings,
        embedder: Any,
        tokenizer: Any | None = None,
        test_setup: bool = True,
    ) -> None:
        """Initializes the KnowledgeGraphIndexer.

        Args:
            storage_context: Storage context for managing document, vector and graph storage.
            path_settings: Path configuration settings.
            document_storage_type: Type of storage (local or remote).
            kg_search_settings: Knowledge graph search configuration.
            embedder: Embedding model for vector representations.
            tokenizer: Optional tokenizer for token counting.
            test_setup: Whether to use test configuration with limited documents.
        """
        self.path_settings = path_settings
        self.storage_context = storage_context
        self.document_storage_type = document_storage_type
        self.kg_search_settings = kg_search_settings

        self.embedder = embedder
        self.tokenizer = tokenizer

        self.index = None
        self.test_setup = test_setup

    def _init_node_id_to_attr_mappings(self):
        documents = self.storage_context.docstore.docs.items()
        self.node_id_to_text = {k: v.text for k, v in documents}
        # 'path' parameter contains the hierarchical path to the RemNote text block (page name, headers, sub-headers, etc.)
        self.node_id_to_path = {k: v.metadata["path"] for k, v in documents}
        self.node_id_to_line_number = {
            k: v.metadata["line_number"] for k, v in documents
        }

    def get_document_nodes(
        self, node_ids: list[str] | str
    ) -> list[TextNode] | TextNode | None:
        """Retrieves document nodes by their IDs.

        Args:
            node_ids: Single node ID or list of node IDs.

        Returns:
            List of nodes if input is a list, single node or None otherwise.
        """
        nodes = self.index.property_graph_store.get_llama_nodes(node_ids)
        if isinstance(node_ids, list):
            return nodes

        return next(iter(nodes), None)

    def remove_document_nodes(
        self, nodes_to_remove_labels: list[str], node_label_to_node_id: dict[str, str]
    ) -> None:
        """Removes document nodes and updates their parent relationships.

        Args:
            nodes_to_remove_labels: Labels of nodes to remove.
            node_label_to_node_id: Mapping from node labels to node IDs.
        """
        nodes_to_remove = []
        parents_updated = {}

        for node_label in nodes_to_remove_labels:
            node_id = node_label_to_node_id[node_label]
            node = self.get_document_nodes(node_id)
            parent_node_id = node.parent_node.node_id
            if parent_node_id in parents_updated:
                parent_node = parents_updated[parent_node_id]
            else:
                parent_node = self.get_document_nodes(node.parent_node.node_id)
                parents_updated[parent_node_id] = parent_node
            parents_updated[parent_node_id] = self.update_document_child_nodes(
                parent_node, child_ids_to_remove=[node_id]
            )
            nodes_to_remove.append(node_id)

        if nodes_to_remove:
            self.index.property_graph_store.delete_llama_nodes(nodes_to_remove)
        if parents_updated:
            self.index.property_graph_store.upsert_llama_nodes(
                list(parents_updated.values())
            )

    def update_document_child_nodes(
        self,
        node: TextNode,
        child_ids_to_add: list[str] | None = None,
        child_ids_to_remove: list[str] | None = None,
    ) -> TextNode:
        """Updates child node relationships for a given node.

        Args:
            node: Parent node to update.
            child_ids_to_add: Child node IDs to add.
            child_ids_to_remove: Child node IDs to remove.

        Returns:
            Updated node with modified child relationships.
        """
        # Reset child nodes
        if child_ids_to_add is None and child_ids_to_remove is None:
            node.metadata.pop("child_ids", None)
            node.relationships.pop(NodeRelationship.CHILD, None)

        if child_ids_to_add:
            child_node_ids = node.metadata.get("child_ids", [])
            child_node_ids += child_ids_to_add
            node.metadata["child_ids"] = child_node_ids
            child_nodes = node.relationships.get(NodeRelationship.CHILD, [])
            for child_id_to_add in child_ids_to_add:
                related_info = RelatedNodeInfo(
                    node_id=child_id_to_add,
                    metadata={
                        "title": self.get_document_nodes(child_id_to_add).metadata[
                            "original_text"
                        ]
                    },
                )
                child_nodes.append(related_info)
            node.relationships[NodeRelationship.CHILD] = child_nodes

        if child_ids_to_remove:
            if "child_ids" in node.metadata:
                node.metadata["child_ids"] = [
                    child_id
                    for child_id in node.metadata["child_ids"]
                    if child_id not in child_ids_to_remove
                ]
                node.relationships[NodeRelationship.CHILD] = [
                    child
                    for child in node.relationships[NodeRelationship.CHILD]
                    if child.node_id not in child_ids_to_remove
                ]

        return node

    @staticmethod
    def get_subtree_label(node_label: str) -> str:
        """Extracts subtree identifier from node label.

        Args:
            node_label: Node label in format 'subtree_X_leaf_Y'.

        Returns:
            Subtree identifier.
        """
        return node_label.split("_")[1]

    def merge_multiple_subtrees(
        self,
        merge_combination: list[str],
        first_node_id: str,
        first_node_parent: TextNode,
        nodes_to_remove: list[str],
        node_labels_to_update: dict[str, str],
        node_label_to_node_id: dict[str, str],
        nodes_to_update: list[TextNode],
    ) -> tuple[TextNode, list[str], dict[str, str], list[TextNode]]:
        """Merges multiple subtrees into a single node.

        Args:
            merge_combination: List of node labels to merge.
            first_node_id: ID of the first node in the merge.
            first_node_parent: Parent node of the first node.
            nodes_to_remove: Accumulator for nodes to remove.
            node_labels_to_update: Mapping of old to new node IDs.
            node_label_to_node_id: Mapping from labels to node IDs.
            nodes_to_update: Accumulator for nodes to update.

        Returns:
            Tuple of (updated parent node, nodes to remove, label updates, nodes to update).
        """
        # We merge all subtrees (both parents and childs) into one node (parent of the first leaf node)
        current_subtree_label = self.get_subtree_label(merge_combination[0])
        merged_text = (
            self.node_id_to_path[first_node_id][-1]
            + "\n"
            + self.node_id_to_text[first_node_id]
        )
        nodes_to_remove.append(first_node_id)
        node_labels_to_update[first_node_id] = first_node_parent.node_id
        parents_to_remove = set()

        for node in merge_combination[1:]:
            subtree_label = self.get_subtree_label(node)
            node_id = node_label_to_node_id[node]
            node_text = self.node_id_to_text[node_id]
            parent_node_id = self.get_document_nodes(node_id).parent_node.node_id

            nodes_to_remove.append(node_id)
            # Redirect removed node to the retained one
            node_labels_to_update[node_id] = first_node_parent.node_id
            # We keep only one node (first_node_parent) so other subtrees (both leaves and their parents) are removed
            if parent_node_id != first_node_parent.node_id:
                parents_to_remove.add(parent_node_id)

            if subtree_label == current_subtree_label:
                merged_text += node_text
            else:
                merged_text += (
                    " > ".join(self.node_id_to_path[node_id]) + "\n" + node_text
                )
                current_subtree_label = subtree_label

        # Remove all child nodes, all their texts are already gathered in merged_text
        first_node_parent = self.update_document_child_nodes(first_node_parent)
        first_node_parent.metadata["original_text"] = merged_text
        first_node_parent.text = merged_text
        nodes_to_update.append(first_node_parent)
        grand_parents_updated = {}

        for parent_to_remove in parents_to_remove:
            grand_parent_id = self.get_document_nodes(
                parent_to_remove
            ).parent_node.node_id
            if grand_parent_id in grand_parents_updated:
                grand_parent = grand_parents_updated[grand_parent_id]
            else:
                grand_parent = self.get_document_nodes(grand_parent_id)
                grand_parents_updated[grand_parent_id] = grand_parent
            grand_parents_updated[grand_parent_id] = self.update_document_child_nodes(
                grand_parent, child_ids_to_remove=[parent_to_remove]
            )
            nodes_to_remove.append(parent_to_remove)
            # Redirect removed parent node to the retained one
            node_labels_to_update[parent_to_remove] = first_node_parent.node_id
        nodes_to_update.extend(list(grand_parents_updated.values()))

        return (
            first_node_parent,
            nodes_to_remove,
            node_labels_to_update,
            nodes_to_update,
        )

    def merge_subtree(
        self,
        merge_combination: list[str],
        first_node: TextNode,
        first_node_parent: TextNode,
        nodes_to_remove: list[str],
        node_labels_to_update: dict[str, str],
        node_label_to_node_id: dict[str, str],
        nodes_to_update: list[TextNode],
    ) -> tuple[TextNode, TextNode, dict[str, str], list[TextNode]]:
        """Merges nodes within a single subtree.

        Args:
            merge_combination: List of node labels to merge.
            first_node: First node to merge into.
            first_node_parent: Parent of the first node.
            nodes_to_remove: Accumulator for nodes to remove.
            node_labels_to_update: Mapping of old to new node IDs.
            node_label_to_node_id: Mapping from labels to node IDs.
            nodes_to_update: Accumulator for nodes to update.

        Returns:
            Tuple of (merged node, parent node, label updates, nodes to update).
        """
        merged_text = first_node.text

        for node in merge_combination[1:]:
            try:
                node_id = node_label_to_node_id[node]
                node_text = self.node_id_to_text[node_id]
                merged_text += "\n" + node_text
                nodes_to_remove.append(node_id)
                # Redirect removed node to the retained one
                node_labels_to_update[node_id] = first_node.node_id
            except (KeyError, ValueError) as e:
                logger.error(f"Error merging node {node}: {e}", exc_info=True)

        first_node.text = merged_text
        nodes_to_update.append(first_node)
        first_node_parent = self.update_document_child_nodes(
            first_node_parent, child_ids_to_remove=nodes_to_remove
        )
        nodes_to_update.append(first_node_parent)
        return first_node, first_node_parent, node_labels_to_update, nodes_to_update

    def merge_nodes(
        self,
        nodes_to_merge_labels: list[list[str]],
        node_label_to_node_id: dict[str, str],
    ) -> dict[str, str]:
        """Merges multiple node groups based on LLM recommendations.

        Args:
            nodes_to_merge_labels: List of node label groups to merge.
            node_label_to_node_id: Mapping from labels to node IDs.

        Returns:
            Updated node label to node ID mapping.
        """
        nodes_to_remove, nodes_to_update = [], []
        node_labels_to_update = {}

        for merge_combination in nodes_to_merge_labels:
            if len(merge_combination) <= 1:
                continue
            unique_subtrees = {self.get_subtree_label(x) for x in merge_combination}
            first_node_id = node_label_to_node_id[merge_combination[0]]
            first_node = self.get_document_nodes(first_node_id)
            first_node_parent = self.get_document_nodes(first_node.parent_node.node_id)

            if len(unique_subtrees) > 1:
                (
                    first_node_parent,
                    nodes_to_remove,
                    node_labels_to_update,
                    nodes_to_update,
                ) = self.merge_multiple_subtrees(
                    merge_combination,
                    first_node_id,
                    first_node_parent,
                    nodes_to_remove,
                    node_labels_to_update,
                    node_label_to_node_id,
                    nodes_to_update,
                )
            else:
                (
                    first_node,
                    first_node_parent,
                    node_labels_to_update,
                    nodes_to_update,
                ) = self.merge_subtree(
                    merge_combination,
                    first_node,
                    first_node_parent,
                    nodes_to_remove,
                    node_labels_to_update,
                    node_label_to_node_id,
                    nodes_to_update,
                )

        if nodes_to_remove:
            self.index.property_graph_store.delete_llama_nodes(nodes_to_remove)
        if nodes_to_update:
            self.index.property_graph_store.upsert_llama_nodes(nodes_to_update)

        # Update node_label_to_node_id dictionary for the nodes that were merged
        if node_labels_to_update:
            for node_label, node_id in node_label_to_node_id.copy().items():
                if node_id in node_labels_to_update:
                    node_label_to_node_id[node_label] = node_labels_to_update[node_id]

        return node_label_to_node_id

    def update_relations(
        self, triplets: list[dict[str, Any]], node_label_to_node_id: dict[str, str]
    ):
        """Updates graph with entity and relation triplets.

        Args:
            triplets: List of triplet dictionaries containing subject, predicate, object information.
            node_label_to_node_id: Mapping from labels to node IDs.
        """
        entity_map = {}
        entities, relations, nodes_to_update = [], [], []

        for triplet in triplets:
            subject_source_id, object_source_id = (
                triplet["subject_source_id"],
                triplet["object_source_id"],
            )
            if subject_source_id == object_source_id:
                subject_node = object_node = self.get_document_nodes(
                    node_label_to_node_id[subject_source_id]
                )
            else:
                results = self.get_document_nodes(
                    [
                        node_label_to_node_id[subject_source_id],
                        node_label_to_node_id[object_source_id],
                    ]
                )
                if len(results) == 1:
                    subject_node = object_node = results[0]
                elif len(results) == 2:
                    subject_node, object_node = results
                else:
                    raise ValueError(
                        f"Unexpected nodes number returned from the Docstore ({len(results)})"
                    )

            subject_key = (triplet["subject"], triplet["subject_type"])
            object_key = (triplet["object"], triplet["object_type"])

            if subject_key not in entity_map:
                entity_map[subject_key] = CustomEntityNode(
                    name=triplet["subject"], label=triplet["subject_type"]
                )
            if object_key not in entity_map:
                entity_map[object_key] = CustomEntityNode(
                    name=triplet["object"], label=triplet["object_type"]
                )

            relation = Relation(
                label=triplet["predicate"],
                source_id=entity_map[subject_key].id,
                target_id=entity_map[object_key].id,
            )

            for entity_type, entity_node in zip(
                (subject_key, object_key), (subject_node, object_node), strict=False
            ):
                # This is the set of rules that are necessary for the LLamaIndex structures, refer to the source code for more details
                existing_nodes = entity_node.metadata.get(KG_NODES_KEY, [])
                existing_relations = entity_node.metadata.get(KG_RELATIONS_KEY, [])
                existing_nodes.append(entity_map[entity_type])
                entity_node.metadata[KG_NODES_KEY] = existing_nodes

                if relation not in existing_relations:
                    existing_relations.append(relation)
                    entity_node.metadata[KG_RELATIONS_KEY] = existing_relations

                if TRIPLET_SOURCE_KEY not in entity_map[entity_type].properties:
                    entity_map[entity_type].properties[TRIPLET_SOURCE_KEY] = (
                        entity_node.id_
                    )
                    relation.properties[TRIPLET_SOURCE_KEY] = entity_node.id_

                nodes_to_update.append(entity_node)

            entities.append(entity_map[subject_key])
            if subject_node != object_node:
                entities.append(entity_map[object_key])

            relations.append(relation)

        if entities:
            self.index.property_graph_store.upsert_nodes(entities)
        if relations:
            self.index.property_graph_store.upsert_relations(relations)
        if nodes_to_update:
            self.index.property_graph_store.upsert_llama_nodes(nodes_to_update)

    def get_prompt_input_from_subtrees(
        self, subgraph_tailing_subtrees: list[list[str]]
    ) -> tuple[str, dict[str, str]]:
        """Generates prompt input from subtree structures.

        Args:
            subgraph_tailing_subtrees: List of subtrees containing leaf node IDs.

        Returns:
            Tuple of (formatted prompt input, node label to ID mapping).
        """
        texts, node_label_to_node_id = {}, {}
        prompt_input = ""

        for i, subtree in enumerate(subgraph_tailing_subtrees):
            texts[i], line_numbers = {}, {}

            for j, leaf in enumerate(subtree):
                texts[i][j] = self.node_id_to_text[leaf]
                line_numbers[j] = self.node_id_to_line_number[leaf]
                node_label_to_node_id[f"subtree_{i}_leaf_{j}"] = leaf

            prefix = " > ".join(self.node_id_to_path[subtree[0]]) + " >"
            gathered_leaves = "\n".join(
                f"leaf_{k}: (line {line_numbers[k]}) " + f'"{text}"'
                for k, text in texts[i].items()
            )
            subtree_text = f'subtree_{i}:\nprefix: "{prefix}"\n{gathered_leaves}\n'
            prompt_input += subtree_text

        return prompt_input, node_label_to_node_id

    def process_subgraph(self, subgraph: nx.DiGraph, model: Ollama, prompt: str) -> int:
        """Processes a single subgraph to extract entities and relations.

        Args:
            subgraph: NetworkX directed graph representing document structure.
            model: LLM for processing.
            prompt: Template prompt for the LLM.

        Returns:
            Total tokens used in processing.
        """
        leaves = [node for node, degree in subgraph.out_degree() if degree == 0]
        subgraph_tailing_subtrees = []
        checked_leaves = set()

        for leaf in leaves:
            if leaf in checked_leaves:
                continue

            parents = list(subgraph.predecessors(leaf))
            assert len(parents) == 1, (
                f"Unexpected relation: one node has multiple parents (node {leaf})"
            )

            # Find subtree that contains current leaf parent and its other leaves
            subtree = subgraph.successors(parents[0])
            subtree = [
                x
                for x in sorted(subtree, key=lambda y: self.node_id_to_line_number[y])
                if x in leaves
            ]
            checked_leaves.update(subtree)
            subgraph_tailing_subtrees.append(subtree)

        def get_min_line_number(subtree: list[str]) -> int:
            """Gets minimum line number from subtree nodes."""
            return min(self.node_id_to_line_number[node_id] for node_id in subtree)

        subgraph_tailing_subtrees = sorted(
            subgraph_tailing_subtrees, key=get_min_line_number
        )
        prompt_input, node_label_to_node_id = self.get_prompt_input_from_subtrees(
            subgraph_tailing_subtrees
        )
        prompt_filled = prompt.format(
            text=prompt_input,
            allowed_entity_types=[x.value for x in KnowledgeGraphEntity],
            allowed_relation_types=[x.value for x in KnowledgeGraphRelation],
        )

        if self.tokenizer is not None and self.test_setup:
            token_counts = len(self.tokenizer.encode(prompt_input))
            if token_counts > MAX_TOKEN_COUNTS_PER_CALL:
                return 0

        model_output = model.complete(prompt_filled)
        usage = model_output.raw.get("usage", {})
        if not model_output:
            return 0
        try:
            structured_output = json.loads(clean_json_markdown(model_output.text))
        except json.decoder.JSONDecodeError:
            return 0

        self.remove_document_nodes(
            structured_output["to_remove"], node_label_to_node_id
        )
        node_label_to_node_id = self.merge_nodes(
            structured_output["to_merge"], node_label_to_node_id
        )
        self.update_relations(structured_output["triplets"], node_label_to_node_id)

        return usage.get("total_tokens", 0)

    def generate_nx_graph_from(
        self, nodes: list[str], relation_triplets: list[tuple[str, str, str]]
    ) -> nx.DiGraph:
        """Generates NetworkX graph from nodes and relation triplets.

        Args:
            nodes: List of node IDs.
            relation_triplets: List of (source, relation, target) tuples.

        Returns:
            NetworkX directed graph.
        """
        networkx = require_dependency(nx, NETWORKX_REQUIRED_ERROR)

        graph = networkx.DiGraph()

        nodes_to_add, edges_to_add = [], []
        all_unique_node_ids = set(
            nodes
            + list(
                chain(*[(node_1, node_2) for node_1, _, node_2 in relation_triplets])
            )
        )
        all_unique_nodes = self.index.property_graph_store.get(
            ids=list(all_unique_node_ids)
        )

        def _chunk_label(text: str) -> str:
            """Extracts a readable label from a ChunkNode's raw text."""
            for line in text.splitlines():
                clean = line.lstrip("#").strip()
                if clean:
                    return clean
            return text.strip()

        node_id_to_text = {}
        node_id_to_hover = {}  # full hover text (name + [TYPE] if available)

        for node in all_unique_nodes:
            if isinstance(node, EntityNode):
                name = node.properties.get("entity_name", node.name)
                label = node.label
                node_id_to_text[node.id] = name
                node_id_to_hover[node.id] = (
                    f"{name} [{label}]" if label and label.lower() != "entity" else name
                )
            elif isinstance(node, ChunkNode):
                text = _chunk_label(node.text)
                node_id_to_text[node.id] = text
                node_id_to_hover[node.id] = text

        _label_suffix_re = re.compile(r"\s*\(Label:[^)]*\)\s*$")

        for node_id in all_unique_node_ids:
            if node_id in node_id_to_text:
                text = node_id_to_text[node_id]
                hover = node_id_to_hover[node_id]
            else:
                text = _label_suffix_re.sub("", str(node_id)).strip()
                hover = text
            nodes_to_add.append((node_id, {"text": text, "hover": hover}))

        edges_to_add.extend(
            (relation[0], relation[2], {"relation": relation[1]})
            for relation in relation_triplets
        )

        graph.add_nodes_from(nodes_to_add)
        graph.add_edges_from(edges_to_add)
        return graph

    @staticmethod
    def _truncate_graph_label(text: str, max_len: int = 60) -> str:
        text = " ".join(str(text).split())
        if len(text) <= max_len:
            return text
        return text[: max_len - 1] + "…"

    def get_graph_visualization(
        self,
        nodes: list[str],
        relation_triplets: list[tuple[str, str, str]],
        title: str | None = None,
    ) -> go.Figure:
        """Generates interactive Plotly visualization of the knowledge graph.

        Args:
            nodes: List of node IDs to visualize.
            relation_triplets: List of (source, relation, target) tuples.
            title: The plot title.

        Returns:
            Plotly Figure object for visualization.
        """
        graph = self.generate_nx_graph_from(nodes, relation_triplets)
        networkx = require_dependency(nx, NETWORKX_REQUIRED_ERROR)

        pos = networkx.spring_layout(
            graph, k=SPRING_LAYOUT_K, iterations=SPRING_LAYOUT_ITERATIONS
        )
        pos = {n: (float(x), float(y)) for n, (x, y) in pos.items()}

        node_id_to_full_text = dict(graph.nodes(data="text"))
        node_id_to_hover_text = dict(graph.nodes(data="hover"))
        node_id_to_short_text = {
            node_id: self._truncate_graph_label(text)
            for node_id, text in node_id_to_full_text.items()
        }

        degrees = dict(graph.degree())
        annotations = []

        edge_x, edge_y = [], []
        edge_label_x, edge_label_y, edge_label_text = [], [], []
        for edge in graph.edges(data=True):
            u, v, data = edge
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

            mid_x = (x0 + x1) / 2
            mid_y = (y0 + y1) / 2
            edge_label_x.append(mid_x)
            edge_label_y.append(mid_y)

            relation = data.get("relation", "RELATES_TO")
            rel_display = {"CHILD": "HAS CHILD", "PARENT": "HAS PARENT"}.get(
                relation, relation
            )
            # Hover text for edges
            edge_label_text.append(
                node_id_to_short_text.get(u, u)
                + " → "
                + rel_display
                + " → "
                + node_id_to_short_text.get(v, v)
            )

            # Arrow pointing toward target node
            annotations.append(
                {
                    "x": x1,
                    "y": y1,
                    "ax": x0,
                    "ay": y0,
                    "xref": "x",
                    "yref": "y",
                    "axref": "x",
                    "ayref": "y",
                    "showarrow": True,
                    "arrowhead": 2,
                    "arrowsize": 1.2,
                    "arrowwidth": 1,
                    "arrowcolor": "#555",
                    "opacity": 0.6,
                }
            )

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            line={"width": 0.5, "color": "#888"},
            hoverinfo="none",
            mode="lines",
        )
        edge_hover_trace = go.Scatter(
            x=edge_label_x,
            y=edge_label_y,
            mode="markers",
            marker={"size": 8, "opacity": 0},
            hoverinfo="text",
            hovertext=edge_label_text,
        )

        node_x, node_y, node_labels, node_hovertext, node_degrees = [], [], [], [], []
        for node in graph.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_labels.append(node_id_to_short_text.get(node, str(node)))
            node_hovertext.append(
                node_id_to_hover_text.get(
                    node, node_id_to_short_text.get(node, str(node))
                )
            )
            node_degrees.append(degrees.get(node, 1))

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            textposition="top center",
            text=node_labels,
            hovertext=node_hovertext,
            hoverinfo="text",
            hoverlabel={
                "bgcolor": "#1f2c34",
                "bordercolor": "#00a884",
                "font": {"size": 12, "color": "#e9edef"},
            },
            marker={
                "showscale": True,
                "colorscale": [
                    [0, "#1f2c34"],
                    [0.25, "#0ea5e9"],
                    [0.6, "#00a884"],
                    [1.0, "#a855f7"],
                ],
                "size": 15,
                "color": node_degrees,
                "colorbar": {
                    "thickness": 12,
                    "title": {
                        "text": "Degree",
                        "side": "right",
                        "font": {"color": "#8696a0"},
                    },
                    "tickfont": {"color": "#8696a0"},
                    "xanchor": "left",
                },
                "line": {"width": 1.5, "color": "#0b141a"},
            },
        )

        fig = go.Figure(
            data=[edge_trace, edge_hover_trace, node_trace],
            layout=go.Layout(
                title={
                    "text": title,
                    "font": {
                        "size": 14,
                        "color": "#8696a0",
                        "family": "Inter, sans-serif",
                    },
                    "x": 0,
                    "xanchor": "left",
                    "y": 1,
                    "yanchor": "top",
                    "pad": {"t": 10, "l": 26},
                }
                if title
                else None,
                showlegend=False,
                hovermode="closest",
                margin={"b": 20, "l": 60, "r": 60, "t": 52 if title else 40},
                xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
                yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
                annotations=annotations,
                autosize=True,
                hoverlabel={
                    "bgcolor": "#1f2c34",
                    "bordercolor": "#2a3942",
                    "font": {"size": 12, "color": "#e9edef"},
                },
            ),
        )

        return fig

    def process_implicit_graph(self, model: Ollama, processing_prompt: str):
        """Processes graph built by ImplicitPathExtractor.

        The processing involves the following steps:
            1. Get all connected subgraphs.
            2. For each connected subgraph:
                - Get all its leaves and find "tailing" subtrees that contain only these leaves and their parents.
                - Sort all the nodes in the subtrees based on the number of lines of text they represent.
                - Generate a prompt from all the subtrees to send it to the LLM.
                - Ask the LLM to find the leaves (or whole subtrees) that should be merged. We need this merging,
                because some of the graph nodes contain text parts that make more sense as a whole text block, such as
                list elements or formulas split across separate lines, etc.
                - Check whether we need to remove any nodes (e.g., failed OCR results or non-informative website/blog information).
                - Extract entities and relations, such as "Gradient checkpointing" (entity) -> "IS_A" (relation) -> "Memory-efficient backpropagation technique" (entity).
                - Process the information using LLM: merge nodes, delete garbage nodes, add relation triplets to the graph.

        Args:
            model: LLM used to process subgraphs
            processing_prompt: A prompt for the provided LLM
        """
        logger.info("Processing Implicit Graph...")
        networkx = require_dependency(nx, NETWORKX_REQUIRED_ERROR)

        nodes = list(self.index.property_graph_store.graph.nodes.keys())
        edges = [
            (x.source_id, x.target_id)
            for k, x in self.index.property_graph_store.graph.relations.items()
            if x.id == "CHILD"
        ]

        graph = networkx.DiGraph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from(edges)
        graph.remove_nodes_from(list(networkx.isolates(graph)))

        # Get all connected subgraphs
        subgraphs = [
            graph.subgraph(c).copy()
            for c in networkx.weakly_connected_components(graph)
        ]

        total_tokens = 0
        pbar = tqdm(subgraphs, desc="Subgraphs processing")
        for subgraph in pbar:
            try:
                tokens_used = self.process_subgraph(subgraph, model, processing_prompt)
                total_tokens += tokens_used
                pbar.set_postfix({"total_tokens": total_tokens})
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                logger.error(f"Error processing subgraph: {e}", exc_info=True)

        if self.document_storage_type == StorageType.local:
            self.index.storage_context.persist(
                persist_dir=str(self.path_settings.local_storage_dir)
            )

    def get_embeddings(self):
        """Generates and stores embeddings for document nodes and graph entities."""
        if self.index.vector_store is None:
            raise ValueError(
                "index.vector_store is None. Ensure Vector Store is properly attached to the index."
            )

        # Check if vector store already has embeddings
        if isinstance(self.index.vector_store, SimpleVectorStore):
            if self.index.vector_store.data.embedding_dict:
                return
        elif isinstance(self.index.vector_store, PineconeVectorStore):
            # Check Pinecone index stats
            stats = self.index.vector_store.client.describe_index_stats()
            if stats.get("total_vector_count", 0) > 0:
                return
        elif isinstance(self.index.vector_store, RedisVectorStore):
            # Use the sync Redis client directly to avoid asyncio.run() / ThreadPoolExecutor hacks
            try:
                sync_client = self.index.vector_store._redis_client
                info = sync_client.ft("llama_index").info()
                if info.get("num_docs", 0) > 0:
                    return
            except Exception:
                pass
        else:
            raise ValueError(
                f"Unexpected Vector Store type: {type(self.index.vector_store)}"
            )

        self.index.vector_store.stores_text = True
        document_ids = list(self.index.storage_context.docstore.docs.keys())
        documents = self.get_document_nodes(document_ids)
        documents = [document for document in documents if document.embedding is None]
        graph_entities = [
            x
            for x in self.index.property_graph_store.get()
            if isinstance(x, EntityNode)
        ]
        document_texts = [
            node.get_content(metadata_mode=MetadataMode.EMBED) for node in documents
        ]
        graph_entity_texts = [
            x.properties.get("entity_name", str(x)) for x in graph_entities
        ]
        nodes_to_update = []

        embeddings = self.embedder.get_text_embedding_batch(
            document_texts, show_progress=True
        )
        for node, embedding in tqdm(
            zip(documents, embeddings, strict=False),
            desc="Getting embeddings for llama nodes",
        ):
            node.embedding = embedding
            node = make_json_serializable(node, "metadata")
            nodes_to_update.append(node)

        embeddings = self.embedder.get_text_embedding_batch(
            graph_entity_texts, show_progress=True
        )

        for node, embedding in tqdm(
            zip(graph_entities, embeddings, strict=False),
            desc="Getting embeddings for graph entities",
        ):
            node = make_json_serializable(node, "properties")
            entity_text = node.properties.get("entity_name", str(node))
            nodes_to_update.append(
                TextNode(
                    text=entity_text,
                    metadata={VECTOR_SOURCE_KEY: node.id, **node.properties},
                    embedding=[*embedding],
                )
            )
            nodes_to_update[-1].id_ = node.id

        self.index.vector_store.add(nodes_to_update)

        if self.document_storage_type == StorageType.local:
            self.index.storage_context.persist(
                persist_dir=str(self.path_settings.local_storage_dir)
            )

    def build_index(
        self,
        documents: list[TextNode] | None = None,
        llm: dict[str, Any] | None = None,
        graph_index_prompt: str | None = None,
    ) -> None:
        """Builds a new PropertyGraphIndex from documents.

        Args:
            documents: List of document nodes to index. If None, uses documents from storage context.
            llm: LLM configuration parameters.
            graph_index_prompt: Prompt for graph processing.
        """
        self._init_node_id_to_attr_mappings()

        if documents is None:
            documents = list(self.storage_context.docstore.docs.values())
            assert documents, (
                "The documents are not provided and not found in Storage Context's docstore."
            )

        model = Ollama(**llm, json_mode=True)
        # First path extractor that generates graph based on PARENT/CHILD relations in the documents
        implicit_extractor = ImplicitPathExtractor()
        if self.test_setup:
            documents = [
                node for node in documents if node.metadata["source"] in TEST_SOURCES
            ]
            assert len(documents) < MAX_DOCUMENTS_TO_INDEX

        logger.info("Start building Property Graph Index...")
        self.index = PropertyGraphIndex(
            nodes=documents,
            storage_context=self.storage_context,
            # vector_store=self.storage_context.vector_store,
            vector_store=self.storage_context.vector_store,
            embed_model=self.embedder,
            kg_extractors=[implicit_extractor],
            use_async=False,
            show_progress=True,
            embed_kg_nodes=False,
        )
        if (
            self.index.vector_store is None
            and self.storage_context.vector_store is not None
        ):
            # Some LlamaIndex versions expose index.vector_store only when _embed_kg_nodes is true.
            self.index._embed_kg_nodes = True

        # Here is the more intelligent processing that uses LLM on a limited number of generated graph nodes.
        self.process_implicit_graph(model, graph_index_prompt)

        # Get embeddings for nodes generated by the first path extractor and entities extracted with LLM
        self.get_embeddings()

    def load_index(self, *, ensure_embeddings: bool = False):
        """Loads a prepared PropertyGraphIndex without mutating it by default.

        Args:
            ensure_embeddings: Generate missing embeddings after loading. This is
                intended for explicit offline build or migration workflows only.
        """
        implicit_extractor = ImplicitPathExtractor()
        logger.info("Start loading Property Graph Index...")
        self.index = load_index_from_storage(
            self.storage_context,
            kg_extractors=[implicit_extractor],
            embed_model=self.embedder,
            use_async=False,
            vector_store=self.storage_context.vector_store,
        )
        logger.info("Property Graph Index loaded")
        if ensure_embeddings:
            self.get_embeddings()

    def get_retriever(self, retriever_params: dict | None = None) -> BaseRetriever:
        """Gets retriever engine.

        Available options:
            - Only vector similarity search using the documents from the graph.
            - Only the vector context search on the graph: searches for similar nodes and returns the relation triplets
            related to the found nodes.
            - Both options.

        Args:
            retriever_params: Parameters (such as "similarity_top_k", "depth") dict, containing settings for the chosen
                retriever options ("VectorIndexRetriever" key for the first option, "VectorContextRetriever"- for the second)

        Returns:
            BaseRetriever: Retriever engine with chosen options as sub-retrievers.
        """
        assert self.index is not None, "Index not built or loaded."
        sub_retrievers = []

        if retriever_params is None:
            retriever_params = self.kg_search_settings.retriever_params

        if retriever_params.get("VectorIndexRetriever"):
            # Vector search only
            nodes_with_embs = self.get_document_nodes(
                list(self.index.storage_context.docstore.docs.keys())
            )
            vector_index = VectorStoreIndex(
                nodes=nodes_with_embs, embed_model=self.embedder
            )
            vector_retriever = vector_index.as_retriever(
                **retriever_params.get("VectorIndexRetriever")
            )
            sub_retrievers.append(vector_retriever)
        context_retriever = None
        if retriever_params.get("VectorContextRetriever"):
            # Vector search + Graph traversal on the results (returns only triplets)
            # Disable Neo4j's vector_query so retriever uses Redis vector store instead
            self.index.property_graph_store.supports_vector_queries = False
            context_retriever = VectorContextRetriever(
                graph_store=self.index.property_graph_store,
                vector_store=self.index.vector_store,
                embed_model=self.embedder,
                **retriever_params.get("VectorContextRetriever"),
            )
            sub_retrievers.append(context_retriever)

        retriever = self.index.as_retriever(
            sub_retrievers=sub_retrievers, **retriever_params
        )
        if context_retriever is not None:
            observe_legacy_retriever(retriever, context_retriever)
        return retriever

    def get_query_engine(
        self, query_engine_params: dict[str, Any] | None = None
    ) -> Any:
        """Gets query engine for the knowledge graph.

        Args:
            query_engine_params: Optional parameters for query engine configuration.

        Returns:
            Query engine instance.
        """
        assert self.index is not None, "Index not built or loaded."
        return self.index.as_query_engine(**query_engine_params)


if __name__ == "__main__":
    ...
    """
    import argparse
    from pathlib import Path

    from backend.configs.enums import ModelRoleType, PromptType
    from backend.configs.models import ModelSettings
    from backend.configs.storage import LocalStorageSettings, StorageSettings
    from backend.knowledge_graph.storage import KnowledgeGraphStorage
    from backend.utils.prompt_engine import PromptEngine
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    parser = argparse.ArgumentParser(description="Build a local property graph index from an existing parsed docstore.")
    parser.add_argument("--output-root", default=None, help="Isolated run root containing storage/.")
    parser.add_argument("--local-storage-dir", default=None, help="Directory with parsed local storage files.")
    parser.add_argument("--raw-data-dir", default=None, help="Optional raw data directory recorded in PathSettings.")
    parser.add_argument("--parsed-pdfs-dir", default=None, help="Optional parsed PDFs directory recorded in PathSettings.")
    parser.add_argument("--parsed-images-dir", default=None, help="Optional parsed images directory recorded in PathSettings.")
    parser.add_argument("--parsed-texts-dir", default=None, help="Optional parsed texts directory recorded in PathSettings.")
    parser.add_argument("--embedder-model-path", default=None, help="Optional local HuggingFace embedder path.")
    parser.add_argument("--ollama-model-name", default="qwen3.5:4b-mlx", help="Local Ollama model for graph processing.")
    parser.add_argument("--ollama-base-url", default="http://127.0.0.1:11434", help="Ollama base URL.")
    parser.add_argument("--ollama-request-timeout", type=float, default=600.0, help="Ollama request timeout in seconds.")
    parser.add_argument("--ollama-context-window", type=int, default=8192, help="Context window passed to LlamaIndex/Ollama.")
    parser.add_argument("--ollama-num-predict", type=int, default=1024, help="Ollama num_predict runtime option.")
    parser.add_argument("--ollama-keep-alive", default="30s", help="Ollama keep_alive value.")
    parser.add_argument("--ollama-num-batch", type=int, default=None, help="Optional Ollama num_batch runtime option.")
    args = parser.parse_args()

    output_root = Path(args.output_root) if args.output_root else None
    default_paths = PathSettings()
    path_settings = PathSettings(
        raw_data_dir=Path(args.raw_data_dir)
        if args.raw_data_dir
        else (output_root / "raw" / "AI Research" if output_root else default_paths.raw_data_dir),
        parsed_pdfs_dir=Path(args.parsed_pdfs_dir)
        if args.parsed_pdfs_dir
        else (output_root / "parsed_pdfs" if output_root else default_paths.parsed_pdfs_dir),
        parsed_images_dir=Path(args.parsed_images_dir)
        if args.parsed_images_dir
        else (output_root / "parsed_images" if output_root else default_paths.parsed_images_dir),
        parsed_texts_dir=Path(args.parsed_texts_dir)
        if args.parsed_texts_dir
        else (output_root / "parsed_texts" if output_root else default_paths.parsed_texts_dir),
        local_storage_dir=Path(args.local_storage_dir)
        if args.local_storage_dir
        else (output_root / "storage" if output_root else default_paths.local_storage_dir),
    )

    local_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    storage_settings = StorageSettings(
        document_storage=local_storage,
        index_storage=local_storage,
        vector_storage=local_storage,
        property_graph_storage=local_storage,
    )
    models_settings = ModelSettings()
    kg_search_settings = KnowledgeGraphSearchSettings()

    kg_storage = KnowledgeGraphStorage(path_settings, storage_settings)
    embedder_model_path = args.embedder_model_path or models_settings.embedder.model_path
    embedder = HuggingFaceEmbedding(
        embedder_model_path,
        trust_remote_code=True,
        device=models_settings.embedder.device,
        embed_batch_size=5,
        local_files_only=bool(args.embedder_model_path),
    )

    prompt_engine = PromptEngine(path_settings.prompts_dir)
    role_settings = getattr(models_settings, ModelRoleType.orchestrator.name)
    prompt_version = role_settings.prompt_version["graph_index"]
    graph_index_prompt, graph_index_system_prompt = prompt_engine.render(
        PromptType.learner_workflow, ModelRoleType.orchestrator, prompt_version, "graph_index"
    )
    role_num_ctx = getattr(role_settings, "num_ctx", 8192)
    role_request_timeout = getattr(role_settings, "request_timeout", 600.0)
    role_top_k = getattr(role_settings, "top_k", 10)
    role_top_p = getattr(role_settings, "top_p", 1.0)
    role_num_predict = getattr(role_settings, "num_predict", 1024)
    role_keep_alive = getattr(role_settings, "keep_alive", None)

    llm_params = {
        "model": args.ollama_model_name or role_settings.model_name,
        "base_url": args.ollama_base_url or role_settings.base_url,
        "temperature": role_settings.temperature,
        "context_window": args.ollama_context_window or role_num_ctx,
        "request_timeout": args.ollama_request_timeout or role_request_timeout,
        "additional_kwargs": {
            "top_k": role_top_k,
            "top_p": role_top_p,
            "num_predict": args.ollama_num_predict or role_num_predict,
        },
    }
    if args.ollama_keep_alive is not None:
        llm_params["keep_alive"] = args.ollama_keep_alive
    elif role_keep_alive is not None:
        llm_params["keep_alive"] = role_keep_alive
    if args.ollama_num_batch is not None:
        llm_params["additional_kwargs"]["num_batch"] = args.ollama_num_batch

    knowledge_graph_indexer = KnowledgeGraphIndexer(
        kg_storage.storage_context,
        path_settings,
        storage_settings.document_storage.storage_type,
        kg_search_settings,
        embedder,
        None,
        test_setup=False,
    )
    knowledge_graph_indexer.build_index(
        llm=llm_params,
        graph_index_prompt=graph_index_system_prompt["system_instruction"] + "\n" + graph_index_prompt,
    )
    print(f"Property graph index built in {path_settings.local_storage_dir}")
    """
    """
    from backend.utils.prompt_engine import PromptEngine
    from backend.configs.storage import StorageSettings
    from backend.configs.models import ModelSettings
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from backend.configs.enums import ModelRoleType, PromptType
    from backend.knowledge_graph.storage import KnowledgeGraphStorage

    storage_settings = StorageSettings()
    models_settings = ModelSettings()
    path_settings = PathSettings()
    kg_search_settings = KnowledgeGraphSearchSettings()

    # To set up local storages, comment the settings lines below to activate non-local storages
    # storage_settings.document_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    # storage_settings.index_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    # storage_settings.vector_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    # storage_settings.property_graph_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)

    kg_storage = KnowledgeGraphStorage(path_settings, storage_settings)
    embedder = HuggingFaceEmbedding(models_settings.embedder.model_path, trust_remote_code=True, embed_batch_size=5)
    # reranker = CohereRerank(api_key=os.environ["COHERE_API_KEY"], top_n=10)
    knowledge_graph_indexer = KnowledgeGraphIndexer(
        kg_storage.storage_context, path_settings, storage_settings.document_storage.storage_type, kg_search_settings,
        embedder, None
    )
    # Uncomment to start building index
    # knowledge_graph_indexer.build_index(
    #     llm=llm_params,
    #     graph_index_prompt=graph_index_system_prompt["system_instruction"] + "\n" + graph_index_prompt,
    # )
    knowledge_graph_indexer.load_index()

    prompt_engine = PromptEngine(path_settings.prompts_dir)
    role_settings = getattr(models_settings, ModelRoleType.orchestrator.name)
    prompt_version = role_settings.prompt_version["graph_index"]
    graph_index_prompt, graph_index_system_prompt = prompt_engine.render(
        PromptType.learner_workflow, ModelRoleType.orchestrator, prompt_version, "graph_index"
    )
    llm_params = role_settings.graph_index_ollama_params()

    retriever_params = {
        "VectorContextRetriever": {
            "include_text": False, "similarity_top_k": 5, "similarity_score": None, "path_depth": 2,
            "include_properties": False
        },
        # "VectorIndexRetriever": {"similarity_top_k": 3, }
    }
    retriever = knowledge_graph_indexer.get_retriever(retriever_params)
    # results = retriever.retrieve("Attention Mechanism")
    results = retriever.retrieve("EAGLE")
    # results = retriever.retrieve('GAN discriminator real fake images')
    print(results)
    """
