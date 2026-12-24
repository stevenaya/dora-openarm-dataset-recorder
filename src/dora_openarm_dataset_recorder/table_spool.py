"""Tables whose columns come from the messages, staged on disk until an episode is committed."""

import os

import pyarrow as pa
import pyarrow.parquet as pq

# The column that holds the metadata of the message, one entry for each key.
METADATA_COLUMN = "metadata"


class BadMessage(ValueError):
    """A message that cannot be a row of its table."""


_FLOAT32 = {}


def as_float32(type):
    """Return the type with every floating-point value in it as float32."""
    result = _FLOAT32.get(type)
    if result is None:
        if pa.types.is_floating(type):
            result = pa.float32()
        elif pa.types.is_list(type):
            result = pa.list_(as_float32(type.value_type))
        elif pa.types.is_struct(type):
            result = pa.struct([(field.name, as_float32(field.type)) for field in type])
        else:
            result = type
        _FLOAT32[type] = result
    return result


class TableSpool:
    """Collect one row per message, keeping at most one batch of them in memory.

    The columns of a row are ``timestamp`` when one is given, then the fields
    of the message, then ``metadata``, a struct with one entry for every key
    of its metadata. A column or a metadata entry that a row lacks is null in
    that row; one that first appears later is null in the earlier rows. A
    column or a metadata entry whose type changes is an error.
    """

    BATCH_ROWS = 512

    def __init__(self, directory, name):
        """Initialize an empty table; the messages supply the columns."""
        self.directory = directory
        self.name = name
        self.fields = {}
        self.metadata_fields = {}
        self.rows = []
        self.batches = 0

    def append(self, value, metadata, *, timestamp=None, bare=None, float32=False):
        """Stage one message as one row.

        The message is one struct; where ``bare`` names a column, an array
        that is not a struct is taken as the one value of that column. With
        ``float32``, the floating-point values of the message are stored as
        float32 whatever the sender's precision; its metadata is not changed.
        """
        narrow = as_float32 if float32 else (lambda type: type)
        row = {}
        if timestamp is not None:
            self._add(row, "timestamp", timestamp, pa.timestamp("ns"))
        # as_py() and to_pylist() copy; an Arrow slice would retain the Dora
        # message and prevent the transport allocation being reused.
        if isinstance(value, pa.StructArray) and len(value) == 1:
            entries = value[0].as_py()
            for field in value.type:
                self._add(row, field.name, entries[field.name], narrow(field.type))
        elif bare is not None and not isinstance(value, pa.StructArray):
            self._add(row, bare, value.to_pylist(), narrow(pa.list_(value.type)))
        else:
            raise BadMessage(
                f"{self.name} takes one struct per message, got {value.type} "
                f"with {len(value)} rows"
            )
        if METADATA_COLUMN in row:
            raise BadMessage(f"{self.name} gives the column {METADATA_COLUMN} twice")
        for key, entry in metadata.items():
            self._note(self.metadata_fields, f"{METADATA_COLUMN}.{key}", key, entry)
        row[METADATA_COLUMN] = dict(metadata)
        self.rows.append(row)
        if len(self.rows) >= self.BATCH_ROWS:
            self.flush()

    def _add(self, row, name, entry, type):
        if name in row:
            raise BadMessage(f"{self.name} gives the column {name} twice")
        row[name] = entry
        self._note(self.fields, name, name, entry, type)

    def _note(self, fields, path, name, entry, type=None):
        known = fields.get(name)
        # A null-typed column carries no type yet (the sender had only None).
        untyped = known is None or pa.types.is_null(known)
        if type is None:
            # A metadata entry: its first value gives its type, and flush()
            # refuses a later value of another type.
            if not untyped:
                return
            try:
                type = pa.array([entry]).type
            except pa.ArrowException as error:
                raise BadMessage(f"{self.name} cannot hold {path}: {error}") from error
        if untyped:
            fields[name] = type
        elif type != known and not pa.types.is_null(type):
            raise BadMessage(
                f"Column type changed during an episode: {self.name}.{path} "
                f"was {known}, got {type}"
            )

    def _schema(self):
        fields = list(self.fields.items())
        if self.metadata_fields:
            fields.append(
                (METADATA_COLUMN, pa.struct(list(self.metadata_fields.items())))
            )
        return pa.schema(fields)

    def flush(self):
        """Write pending rows; retain them if the write fails."""
        if not self.rows:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{self.batches}.parquet"
        temporary = target.with_suffix(".tmp")
        try:
            table = pa.Table.from_pylist(self.rows, schema=self._schema())
        except (pa.ArrowException, TypeError) as error:
            raise BadMessage(
                f"Column type changed during an episode: {self.name}: {error}"
            ) from error
        pq.write_table(table, temporary)
        os.replace(temporary, target)
        self.batches += 1
        self.rows.clear()

    def write_to(self, output_path):
        """Assemble the table one batch at a time, widened to all it came to hold.

        Staged batches stay until dataset metadata commits, so a failed finish
        can be retried, including after more messages have arrived.
        """
        self.flush()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(".tmp")
        schema = self._schema()
        empty = schema.empty_table()
        with pq.ParquetWriter(temporary, schema) as writer:
            for index in range(self.batches):
                with pq.ParquetFile(self.directory / f"{index}.parquet") as batch:
                    table = batch.read(use_threads=False)
                if self.metadata_fields:
                    table = self._with_every_metadata_entry(table)
                writer.write_table(
                    pa.concat_tables([empty, table], promote_options="default")
                )
        os.replace(temporary, output_path)

    def _with_every_metadata_entry(self, table):
        """Give the metadata of a batch the entries that later batches added."""
        staged = (
            table[METADATA_COLUMN].combine_chunks()
            if METADATA_COLUMN in table.column_names
            else None
        )
        entries = [
            staged.field(key).cast(type)
            if staged is not None and staged.type.get_field_index(key) >= 0
            else pa.nulls(len(table), type)
            for key, type in self.metadata_fields.items()
        ]
        metadata = pa.StructArray.from_arrays(entries, list(self.metadata_fields))
        if staged is not None:
            table = table.drop_columns(METADATA_COLUMN)
        return table.append_column(METADATA_COLUMN, metadata)
