"""Transactional staging and committing of configuration changes."""

from __future__ import annotations

from contextlib import contextmanager
from types import TracebackType
from typing import Any, Callable, Dict, Optional, Sequence, Type, TYPE_CHECKING

from .backward_compatibility import ExceptionGroup
from .warnings import DataValidityError, DataValidityErrors, ValidationContext, ValidationResult

if TYPE_CHECKING:
    from .configuration import Configuration as BaseConfiguration


class PostChangeHookError(RuntimeError, ExceptionGroup):
    """One or more post-change hooks failed after a successful commit."""

    def __init__(self, message: str, exceptions: Sequence[Exception]) -> None:
        """Initialize the exception-group base explicitly for Python 3.8."""
        ExceptionGroup.__init__(self, message, exceptions)

    def derive(self, exceptions: Sequence[Exception]) -> ExceptionGroup:
        """Create the same group type for the selected ``exceptions``."""
        return type(self)(self.message, exceptions)


class ConfigurationTransaction:
    """Context manager for temporary configuration mutations.

    Staged objects hold their proposed state directly, so ordinary container
    traversal sees the complete proposal. A context exit commits the changes
    unless an exception or the validation policy requires rollback.

    Mutable values are the real objects. Their in-place mutations deliberately
    cannot be rolled back by this transaction.
    """

    class _Savepoint:
        """A position in the change log, independent of validation."""

        def __init__(self, transaction: "ConfigurationTransaction") -> None:
            self._transaction = transaction
            self._position = None

        def __enter__(self) -> "ConfigurationTransaction._Savepoint":
            if self._position is not None:
                raise RuntimeError("The savepoint is already active")
            self._transaction._require_active()
            self._position = len(self._transaction._changes)
            return self

        def __exit__(self, exception_type, exception, traceback) -> bool:
            try:
                if exception_type is not None:
                    self.rollback()
            finally:
                self._position = None
            return False

        def rollback(self):
            """Undo changes since entry without discarding diagnostics."""
            if self._position is None:
                raise RuntimeError("The savepoint is not active")
            self._transaction._rollback_after(self._position)

    def __init__(
        self,
        configuration: "BaseConfiguration",
        validation: Optional[ValidationContext] = None,
        *,
        before_commit: Optional[Callable[[], None]] = None,
    ) -> None:
        """Create a root-scoped transaction.

        The validation context belongs to the whole transaction.
        A before_commit action runs only after successful validation,
        while changes can still be rolled back if the action fails.
        """
        self._container = configuration._get_root_container()
        self._validation = validation
        self._before_commit = before_commit
        self._changes = []

    @property
    def validation(self) -> ValidationContext:
        """Validation context of the active transaction."""
        self._require_active()
        return self._validation

    @classmethod
    def current(
        cls, configuration: "BaseConfiguration"
    ) -> Optional["ConfigurationTransaction"]:
        """Return the active transaction for ``configuration``, if any."""
        return configuration._get_root_container()._active_transaction

    @classmethod
    @contextmanager
    def use(
        cls,
        configuration: "BaseConfiguration",
        validation: Optional[ValidationContext] = None,
    ):
        """Join an active transaction without changing its validation context."""
        transaction = cls.current(configuration)
        if transaction is None:
            with cls(configuration, validation) as transaction:
                yield transaction
        else:
            if validation is not None and validation is not transaction.validation:
                raise ValueError("An active transaction already owns its validation context")
            with transaction.savepoint():
                yield transaction

    def __enter__(self) -> "ConfigurationTransaction":
        if self._container._active_transaction is not None:
            raise RuntimeError("Use ConfigurationTransaction.use() to join an active transaction")
        if self._container._running_post_change_hooks:
            raise RuntimeError("A configuration cannot be changed from its post-change hooks")
        if self._validation is None:
            self._validation = ValidationContext("set")
        self._container._active_transaction = self
        return self

    def __exit__(
        self,
        exception_type: Optional[Type[BaseException]],
        exception: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> bool:
        self._require_active()
        validation = self.validation
        hooks = {}
        try:
            if exception_type is None:
                validation.add_semantic(
                    ValidationResult.collect(self._container._validate, validation.why)
                )
                if not validation.rollback_required and self._before_commit is not None:
                    # External effects must not precede a raising diagnostic.
                    validation.report()
                    self._before_commit()
                    validation.results.clear()
            if exception_type is not None or validation.rollback_required:
                self._rollback_after(0)
            else:
                hooks = self._commit()
        except BaseException:
            self._rollback_after(0)
            raise
        finally:
            self._changes.clear()
            self._validation = None
            self._container._active_transaction = None

        if exception_type is None:
            self._report(validation, hooks)
        return False

    def _report(self, validation, hooks):
        """Report diagnostics and post-commit hook failures once."""
        errors = []
        try:
            validation.report()
        except ValidationResult as error:
            errors.append(error)

        try:
            if hooks:
                self._run_hooks(hooks)
        except PostChangeHookError as error:
            errors.append(error)

        if len(errors) == 1:
            raise errors[0]
        if errors:
            group = DataValidityErrors if isinstance(errors[0], DataValidityError) else ExceptionGroup
            raise group("Configuration validation and post-change hooks failed", errors)

    def _require_active(self) -> None:
        if self._container._active_transaction is not self:
            raise RuntimeError(
                "A configuration transaction can only be used inside its "
                "active context manager"
            )

    def push(self, change: Any) -> Any:
        """Push a staged change and return it; it must implement rollback."""
        try:
            self._require_active()
        except RuntimeError:
            change.rollback()
            raise
        self._changes.append(change)
        return change

    def savepoint(self) -> "ConfigurationTransaction._Savepoint":
        """Return a structural savepoint in the current transaction."""
        self._require_active()
        return self._Savepoint(self)

    def _rollback_after(self, position: int) -> None:
        """Undo changes after a position in the change log."""
        while len(self._changes) > position:
            self._changes.pop().rollback()

    def _commit(self) -> Dict[Any, Callable[[Any], None]]:
        """Commit staged objects and collect their post-change hooks."""
        hooks = {}
        while self._changes:
            changes = self._changes
            self._changes = []
            for change in changes:
                hook = change.commit()
                if hook:
                    option, callback = hook
                    hooks[option] = callback
        return hooks

    def _run_hooks(self, hooks: Dict[Any, Callable[[Any], None]]) -> None:
        """Run registered ``hooks`` after closing the transaction."""
        errors = []
        self._container._running_post_change_hooks = True
        try:
            for option, hook in hooks.items():
                try:
                    hook(option)
                except Exception as error:
                    errors.append(error)
        finally:
            self._container._running_post_change_hooks = False
        if errors:
            raise PostChangeHookError(
                "Configuration was already committed, but post-change hooks failed",
                errors,
            )

    def __repr__(self) -> str:
        return f"<Configuration transaction for {self._container}>"
