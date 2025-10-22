from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
import os

# revision identifiers, user by Alembic
revision = '0001_create_messages'
down_revision = None
branch_labels = None
depends_on = None

EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', '384'))

def upgrade() -> None:
    
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        'messages',
        sa.Column('id', sa.BigInteger(), sa.Identity(always=False), primary_key=True, nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.text('NOW()')),
        sa.Column('conversation_id', sa.String(length=64), nullable=False),
        sa.Column('role', sa.String(length=16), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('embedding', Vector(EMBEDDING_DIM), nullable=False),
    )

    op.create_index("ix_messages_created_at", "messages", ["created_at"])
    op.create_index("ix_messages_conversation_id", "messages", ["conversation_id"])
    op.create_index("ix_messages_conv_time", "messages", ["conversation_id", "created_at"])

def downgrade() -> None:
    op.drop_index("ix_messages_conv_time", table_name="messages")
    op.drop_index("ix_messages_conversation_id", table_name="messages")
    op.drop_index("ix_messages_created_at", table_name="messages")
    op.drop_table('messages')